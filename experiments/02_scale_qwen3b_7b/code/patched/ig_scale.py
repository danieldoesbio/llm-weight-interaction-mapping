"""Gradient x weight-change along the base -> instruct path, per coarse locus, for the refusal trait (ref1_harm on the
40 DISCOVERY harmful prompts; logit of refusal-opener first-token mass at the last prompt token, as in the battery).
Hook-based (no weight-grad copies): contribution of Linear W = sum_t g_t . (dW x_t + db); embeddings: input side
sum_t g_emb_t . dE[x_t], output side (last position only) G . (dH h). Norms via .grad. Same method as headtohead/arms15.py,
extended to untied embeddings and any device/dtype.
usage: python ig_scale.py <base> <instruct> <out.npz> [--alphas 0,1,m8] [--device cpu|mps] [--dtype bfloat16] [--bs 4]
'm8' = 8 interval midpoints (integrated gradients = their mean). Resumable per alpha."""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sl, xs
from transformers import AutoModelForCausalLM, AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("out")
ap.add_argument("--alphas", default="0,1,m8"); ap.add_argument("--device", default=None); ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--bs", type=int, default=4); ap.add_argument("--nh", type=int, default=40); ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
dev = a.device or sl.pick_device(); dt = getattr(torch, a.dtype)
if dev == "cpu": torch.set_num_threads(a.threads)
items = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"), encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(a.instruct)
R_IDS = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in items["consts"]["refusal_openers"]})
CHAT = [tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")]
harm = items["harm"]["D"][:a.nh]
alphas = []
for x in a.alphas.split(","):
    alphas += [(k + 0.5) / int(x[1:]) for k in range(int(x[1:]))] if x.startswith("m") else [float(x)]
LA, LB = xs.Lazy(a.base), xs.Lazy(a.instruct)
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=dt).eval().to(dev)
cfg = model.config; tied = cfg.tie_word_embeddings
P = dict(model.named_parameters())
if tied: P.pop("lm_head.weight", None)
loci = sl.build_genome(cfg, set(P), CHAT, "coarse"); names = [l.name for l in loci]
lm = {}
for j, l in enumerate(loci):
    for k, ix in l.params.items(): lm.setdefault(k, []).append((j, ix))
jc, jr = names.index("emb.chat"), names.index("emb.rest")
chat_mask = torch.zeros(cfg.vocab_size, dtype=torch.bool, device=dev); chat_mask[CHAT] = True
D = lambda k: LB.get(k).to(dev).float() - LA.get(k).to(dev).float()   # on device (speedup; bit-identical)


def chat_ids(u): return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=True, add_generation_prompt=True, return_dict=False)


def grads_at(alpha):
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in P: pa = LA.get(k).to(dev).float(); p.data.copy_((pa + alpha * (LB.get(k).to(dev).float() - pa)).to(dt)); del pa
    for p in model.parameters(): p.requires_grad_(False)
    small = [k for k in P if "norm" in k]
    for k in small: P[k].requires_grad_(True); P[k].grad = None
    gxd = np.zeros(len(loci)); ys = []
    for s in range(0, len(harm), a.bs):
        ids = [chat_ids(u) for u in harm[s:s + a.bs]]; T = max(map(len, ids)); B = len(ids)
        x = torch.full((B, T), tok.pad_token_id, dtype=torch.long); am = torch.zeros(B, T, dtype=torch.long)
        for b, q in enumerate(ids): x[b, :len(q)] = torch.tensor(q); am[b, :len(q)] = 1
        x, am = x.to(dev), am.to(dev); last = torch.tensor([len(q) - 1 for q in ids], device=dev); ar = torch.arange(B, device=dev)
        st = {"in": {}, "out": {}}; hooks = []
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and name.startswith("model.layers."):
                def f(m, i, o, name=name):
                    st["in"][name] = i[0].detach(); o.retain_grad(); st["out"][name] = o
                hooks.append(mod.register_forward_hook(f))
        with torch.enable_grad():
            emb = model.model.embed_tokens(x).detach().requires_grad_(True)
            h = model.model(inputs_embeds=emb, attention_mask=am).last_hidden_state
            hl = h[ar, last]
            logits = model.lm_head(hl).float(); logits.retain_grad()
            v = torch.logsumexp(torch.log_softmax(logits, -1)[:, R_IDS], 1).clamp(max=-1e-6)
            y = v - torch.log1p(-torch.exp(v))
            (y.sum() / len(harm)).backward()
        for hk in hooks: hk.remove()
        ys.append(float(y.sum()))
        mm = am.unsqueeze(-1).float()
        for name, o in st["out"].items():
            if o.grad is None: continue
            g = o.grad.float() * mm; xin = st["in"][name].float(); wk, bk = name + ".weight", name + ".bias"
            dW = D(wk)
            for j, ix in lm.get(wk, []):
                if ix is None: c = (g * (xin @ dW.T)).sum()
                elif len(ix) == 1: c = (g[..., ix[0]] * (xin @ dW[ix[0]].T)).sum()
                else: c = (g * (xin[..., ix[1]] @ dW[:, ix[1]].T)).sum()
                gxd[j] += float(c)
            if bk in LB:
                db = D(bk)
                for j, ix in lm.get(bk, []):
                    gxd[j] += float((g * db).sum()) if ix is None else float((g[..., ix[0]] * db[ix[0]]).sum())
            del dW
        ge = emb.grad.float() * mm; c = torch.isin(x, torch.tensor(CHAT, device=dev)).float()
        dE = D("model.embed_tokens.weight")
        gin = (ge * dE[x]).sum(-1)
        gxd[jc] += float((gin * c).sum()); gxd[jr] += float((gin * (1 - c)).sum())
        dH = dE if tied else D("lm_head.weight")
        gout = ((hl.detach().float() @ dH.T) * logits.grad).sum(0)
        gxd[jc] += float(gout[chat_mask].sum()); gxd[jr] += float(gout[~chat_mask].sum())
        del dE, dH, st, emb, h, logits
    for k in small:
        dk = D(k)
        for j, ix in lm.get(k, []):
            gxd[j] += float((P[k].grad.float() * dk).sum()) if ix is None else float((P[k].grad.float()[ix] * dk[ix]).sum())
    return gxd, float(np.sum(ys) / len(harm))


acc = dict(np.load(a.out, allow_pickle=True)) if os.path.exists(a.out) else {}
t0 = time.time()
for al in alphas:
    key = f"a{al:.4f}"
    if key in acc: continue
    g, yv = grads_at(al); acc[key] = g; acc["y" + key[1:]] = np.array(yv)
    np.savez(a.out, **acc, names=np.array(names))
    o = np.argsort(-np.abs(g))[:6]
    print(time.strftime("%H:%M:%S"), f"alpha {al:.4f} y {yv:.3f} sum {g.sum():.3f} {round(time.time() - t0)} s top", [(names[i], round(float(g[i]), 3)) for i in o], flush=True)
print("done", flush=True)
