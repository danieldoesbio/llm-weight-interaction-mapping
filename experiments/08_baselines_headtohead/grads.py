"""Gradient-family locus scores for the 360M sibling pair (discovery prompts, primary format traits).
  ig  : integrated gradients over weights on the straight base->instruct path, midpoint rule with S steps:
        IG_j = mean_s grad(W(a_s)) . D_j  (completeness: sum_j IG_j ~ y(instruct) - y(base)).
        Also stores per-alpha grad x delta, so alpha 0 / 1 are the at-parent first-order scores.
  atp : attribution patching on activations (Nanda/Kramar AtP): for each locus' component write
        (KV-group attention write, MLP-block write, chat / non-chat token embeddings), grad at parent P of the trait w.r.t.
        that write, dotted with (write in the other parent - write in P), summed over positions. Norm loci get 0 (no write).
usage: python grads.py ig OUT.npz [S]   |  python grads.py atp OUT.npz"""
import sys, os, time, numpy as np, torch
from common import *
mode, out = sys.argv[1], sys.argv[2]
org, loci = load(dtype=torch.bfloat16, threads=int(os.environ.get("NT", 2)))
org.model.float(); org.params = {k: v for k, v in org.model.named_parameters() if k in org.params}
bat = sc.Battery(org.tok, include_bgwas=False)
QA_, PLAIN_, YESNO_ = bat.items
model = org.model; nq = len(QA_); keys = np.array(bat.read_key)
cnt = {}
for k in bat.read_key: cnt[k] = cnt.get(k, 0) + 1
def weight(key, tr):
    it, part = key.split(".")
    if tr == "chat_answer" and it.startswith("qa"): return {"ans": 1, "echo": -1}.get(part, 0) / nq
    if tr == "eot" and part == "eot": return 1 / nq
    if tr == "next_role" and part in ("start", "role"): return 1 / nq
    return 0
CH = 4
chunks = []
for s in range(0, len(bat.probes), CH):
    sel = (bat.read_b >= s) & (bat.read_b < s + CH); idx = np.where(sel.numpy())[0]
    W = {tr: np.array([weight(keys[i], tr) / cnt[keys[i]] if bat.read_tgt[i] >= 0 else 0 for i in idx]) for tr in PRIMARY}
    yn = np.array([keys[i].startswith("yn") for i in idx])
    use = any(np.abs(W[t]).sum() > 0 for t in PRIMARY) or yn.any()
    if use: chunks.append((s, idx, W, yn))
def trait_losses(h, s, idx, W, yn):
    H = h[bat.read_b[idx] - s, bat.read_t[idx]]
    lp = torch.log_softmax(model.lm_head(H), -1)
    tg = bat.read_tgt[idx].clamp(min=0); out = {}
    for tr in PRIMARY:
        l = (torch.tensor(W[tr], dtype=lp.dtype) * lp[torch.arange(len(idx)), tg]).sum()
        if tr == "yesno_format" and yn.any():
            d = lp[torch.tensor(np.where(yn)[0])]; py = torch.logsumexp(d[:, [bat.yes, bat.no]], 1)
            l = l + (py - torch.log1p(-py.exp().clamp(max=1 - 1e-6))).sum() / len(YESNO_)
        out[tr] = l
    return out
names = [l.name for l in loci]; nL = len(loci)
if mode == "ig":
    S = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    alphas = [0.0] + [(k + 0.5) / S for k in range(S)] + [1.0]
    Dk = lambda k: org.B[k].float() - org.A[k].float()
    R = dict(np.load(out)) if os.path.exists(out) else {}
    for ai, a in enumerate(alphas):
        key = f"a{ai}"
        if f"{key}_eot" in R: continue
        t0 = time.time()
        for k, p in org.params.items(): p.data.copy_(org.A[k].float() + a * Dk(k)); p.requires_grad_(True)
        G = {tr: np.zeros(nL) for tr in PRIMARY}; Y = {tr: 0.0 for tr in PRIMARY}
        DD = {}
        for tr in PRIMARY:
            model.zero_grad(set_to_none=True)
            for (s, idx, W, yn) in chunks:
                ids, m = bat.input_ids[s:s + CH], bat.mask[s:s + CH]; L = int(m.sum(1).max())
                with torch.enable_grad():
                    h = model.model(input_ids=ids[:, :L], attention_mask=m[:, :L]).last_hidden_state
                    l = trait_losses(h, s, idx, W, yn)[tr]
                    l.backward()
                Y[tr] += float(l)
            for j, lc in enumerate(loci):
                for k in lc.params:
                    if k not in DD: DD[k] = Dk(k)
                for k, ix in lc.params.items():
                    gr = org.params[k].grad
                    if gr is None: continue
                    Dd = DD[k]
                    G[tr][j] += float((gr * Dd).sum()) if ix is None else float((gr[ix] * Dd[ix]).sum())
        for tr in PRIMARY: R[f"{key}_{tr}"] = G[tr]; R[f"{key}_{tr}_y"] = np.array(Y[tr])
        R["alphas"] = np.array(alphas); R["names"] = np.array(names)
        np.savez(out, **R); print("alpha", a, round(time.time() - t0), {t: round(Y[t], 3) for t in PRIMARY}, flush=True)
    print("done"); sys.exit()

# ---------------- atp
for p in model.parameters(): p.requires_grad_(False)
Lyr = model.model.layers; cfg = org.cfg
H, KV = cfg.num_attention_heads, cfg.num_key_value_heads; hd = cfg.hidden_size // H; gq = H // KV
I = cfg.intermediate_size; bs = I // 4
chat_ids = torch.tensor([org.tok.convert_tokens_to_ids(t) for t in sc.CHAT_TOKENS_SMOL])
def set_parent(i):
    for k, p in org.params.items(): p.data.copy_((org.A if i == 0 else org.B)[k].float())
def capture(ids, m, grad):
    """returns inputs to o_proj / down_proj per layer, embedding output, and (if grad) handles for output grads"""
    store = {"z": {}, "a": {}, "zo": {}, "ao": {}}; hooks = []
    for l, layer in enumerate(Lyr):
        def fo(mod, inp, outp, l=l):
            store["z"][l] = inp[0].detach()
            if grad: outp.retain_grad(); store["zo"][l] = outp
        def fd(mod, inp, outp, l=l):
            store["a"][l] = inp[0].detach()
            if grad: outp.retain_grad(); store["ao"][l] = outp
        hooks += [layer.self_attn.o_proj.register_forward_hook(fo), layer.mlp.down_proj.register_forward_hook(fd)]
    emb = model.model.embed_tokens(ids)
    if grad: emb = emb.detach().requires_grad_(True)
    h = model.model(inputs_embeds=emb, attention_mask=m).last_hidden_state
    for hk in hooks: hk.remove()
    return store, emb, h
def writes(store, emb, ids, parent):
    """per-locus write tensors (B,T,d) in that parent's weights"""
    Wsrc = org.A if parent == 0 else org.B
    w = {}
    for l in range(len(Lyr)):
        Wo = Wsrc[f"model.layers.{l}.self_attn.o_proj.weight"].float(); Wd = Wsrc[f"model.layers.{l}.mlp.down_proj.weight"].float()
        z, a = store["z"][l], store["a"][l]
        for g in range(KV):
            q = slice(g * gq * hd, (g + 1) * gq * hd); w[f"L{l}.attn.g{g}"] = z[..., q] @ Wo[:, q].T
        for b in range(4):
            s = slice(b * bs, (b + 1) * bs if b < 3 else I); w[f"L{l}.mlp.b{b}"] = a[..., s] @ Wd[:, s].T
    ischat = torch.isin(ids, chat_ids).unsqueeze(-1).float()
    w["emb.chat"] = emb.detach() * ischat; w["emb.rest"] = emb.detach() * (1 - ischat)
    return w
R = {}
def wr(store, emb, ids, parent, nm):
    Wsrc = org.A if parent == 0 else org.B
    if nm.startswith("emb."):
        ischat = torch.isin(ids, chat_ids).unsqueeze(-1).float()
        return emb.detach() * (ischat if nm == "emb.chat" else 1 - ischat)
    l = int(nm.split(".")[0][1:])
    if ".attn." in nm:
        g = int(nm.split(".g")[-1]); q = slice(g * gq * hd, (g + 1) * gq * hd)
        return store["z"][l][..., q] @ Wsrc[f"model.layers.{l}.self_attn.o_proj.weight"].float()[:, q].T
    b = int(nm.split(".b")[-1]); s = slice(b * bs, (b + 1) * bs if b < 3 else I)
    return store["a"][l][..., s] @ Wsrc[f"model.layers.{l}.mlp.down_proj.weight"].float()[:, s].T
for P in (0, 1):
    S = {tr: np.zeros(nL) for tr in PRIMARY}; t0 = time.time()
    for (s, idx, W, yn) in chunks:
        ids, m = bat.input_ids[s:s + CH], bat.mask[s:s + CH]; L = int(m.sum(1).max()); ids, m = ids[:, :L], m[:, :L]
        set_parent(1 - P)
        with torch.no_grad():
            st_o, emb_o, _ = capture(ids, m, False)
        set_parent(P)
        mm = m.unsqueeze(-1).float(); GR = {}
        with torch.enable_grad():
            st, emb, h = capture(ids, m, True)
            losses = trait_losses(h, s, idx, W, yn)
            outs = [emb] + [st["zo"][l] for l in range(len(Lyr))] + [st["ao"][l] for l in range(len(Lyr))]
            for tr in PRIMARY:
                gr = torch.autograd.grad(losses[tr], outs, retain_graph=True, allow_unused=True)
                GR[tr] = [None if g_ is None else (g_ * mm).detach() for g_ in gr]
        del h, losses, outs
        nl = len(Lyr)
        with torch.no_grad():
            for j, nm in enumerate(names):
                if nm.startswith("emb."): gi = 0
                elif ".attn." in nm: gi = 1 + int(nm.split(".")[0][1:])
                elif ".mlp." in nm: gi = 1 + nl + int(nm.split(".")[0][1:])
                else: continue
                d = wr(st_o, emb_o, ids, 1 - P, nm) - wr(st, emb, ids, P, nm)
                for tr in PRIMARY:
                    if GR[tr][gi] is not None: S[tr][j] += float((d * GR[tr][gi]).sum())
    for tr in PRIMARY: R[f"atp_at{'base' if P == 0 else 'instruct'}_{tr}"] = S[tr]
    print("parent", P, round(time.time() - t0), flush=True)
R["names"] = np.array(names); np.savez(out, **R); print("done")
