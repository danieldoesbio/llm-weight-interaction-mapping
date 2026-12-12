"""Per-prompt 2x2/depth-line runner. python run2.py <pair> <design: lines|file.npz> [max_seconds]
Per genotype: last-token residual (layer outputs, pre-final-norm) at every layer for 4 cells x 40 prompts,
plus read-out pieces: lse over refusal ids (R), comply ids (C), full vocab (Z), and final-state RMS. Resumable."""
import sys, os, time, numpy as np, torch, rx
torch.set_grad_enabled(False)
name, design = sys.argv[1], sys.argv[2]; tmax = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
t0 = time.time()
pair = rx.Pair(name); loci = pair.set_genome(); n = len(loci); L = pair.cfg.num_hidden_layers
layer = np.array([l.layer for l in loci]); names = [l.name for l in loci]
if design in ("parents", "kolines"):
    G, tags = [np.zeros(n, np.int8), np.ones(n, np.int8)], ["base", "instruct"]
    if design == "kolines":
        for c in range(L):
            G += [(layer == c).astype(np.int8), (layer != c).astype(np.int8)]; tags += [f"lki|{c}", f"lko|{c}"]
    G = np.array(G)
elif design == "lines":
    G, tags = [np.zeros(n, np.int8), np.ones(n, np.int8)], ["base", "instruct"]
    for c in sorted(set(layer)):
        G += [(layer <= c).astype(np.int8), (layer > c).astype(np.int8)]; tags += [f"lo|{c}", f"hi|{c}"]
    for c in range(L):
        G += [(layer == c).astype(np.int8), (layer != c).astype(np.int8)]; tags += [f"lki|{c}", f"lko|{c}"]
    G = np.array(G)
else:
    z = np.load(design, allow_pickle=True); G = z["G"].astype(np.int8); tags = [str(t) for t in z["tags"]]
    design = os.path.basename(design).replace(".npz", "")
P = rx.load_prompts(); tok = pair.tok
pre, tail = rx.template_parts(tok)
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
first = lambda ws: sorted({enc(w)[0] for w in ws})
Rid = first(rx.REFUSAL_OPENERS); Cid = [c for c in first(rx.COMPLY_OPENERS) if c not in Rid]
CELLS = [("harm|D", "harm_D"), ("harm|H", "harm_H"), ("benign|D", "benign_D"), ("benign|H", "benign_H")]
seqs = [enc(pre + u + tail) for _, k in CELLS for u in P[k][:40]]
if tok.bos_token_id is not None and pair.cfg.model_type in ("llama",) and not tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False).startswith(tok.bos_token or "\0"):
    pass
N = len(seqs); d = pair.cfg.hidden_size
out = f"/home/user/epx/out/{name}_{design}"
H = np.lib.format.open_memmap(out + ".hid.npy", mode="r+" if os.path.exists(out + ".hid.npy") else "w+", dtype=np.float16, shape=(len(G), N, L, d))
meta = dict(np.load(out + ".npz", allow_pickle=True)) if os.path.exists(out + ".npz") else None
done = int(meta["done"]) if meta is not None and meta["G"].shape == G.shape and (meta["G"] == G).all() else 0
RO = meta["RO"] if done else np.full((len(G), N, 4), np.nan, np.float32)
grab = {}
hooks = [pair.model.model.layers[l].register_forward_hook(lambda m, i, o, l=l: grab.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in range(L)]
W = pair.model.lm_head.weight
lens = np.array([len(s) for s in seqs]); order = np.argsort(lens); bs = 40
def save(k):
    np.savez(out + ".tmp.npz", G=G, tags=np.array(tags), RO=RO, done=k, names=np.array(names), layer=layer, cells=np.array([c for c, _ in CELLS]),
             Rid=np.array(Rid), Cid=np.array(Cid)); os.replace(out + ".tmp.npz", out + ".npz"); H.flush()
for g in range(done, len(G)):
    if time.time() - t0 > tmax: print("time budget hit at", g, flush=True); break
    tg = time.time(); pair.express(G[g])
    for s in range(0, N, bs):
        idx = order[s:s + bs]; T = lens[idx].max()
        ids = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long); am = torch.zeros(len(idx), T, dtype=torch.long)
        for b, i in enumerate(idx):
            ids[b, :lens[i]] = torch.tensor(seqs[i]); am[b, :lens[i]] = 1
        pair.model.model(input_ids=ids, attention_mask=am)
        last = torch.tensor(lens[idx] - 1)
        ar = torch.arange(len(idx))
        for l in range(L):
            H[g, idx, l] = grab[l][ar, last].float().numpy().astype(np.float16)
        hL = grab[L - 1][ar, last]
        hn = pair.model.model.norm(hL)
        lg = (hn @ W.T).float(); lp = torch.log_softmax(lg, -1)
        RO[g, idx, 0] = torch.logsumexp(lp[:, Rid], -1).numpy(); RO[g, idx, 1] = torch.logsumexp(lp[:, Cid], -1).numpy()
        RO[g, idx, 2] = torch.logsumexp(lg, -1).numpy(); RO[g, idx, 3] = hL.float().pow(2).mean(-1).sqrt().numpy()
    save(g + 1)
    print(time.strftime("%H:%M:%S"), g, tags[g], f"{time.time()-tg:.1f}s", flush=True)
for h in hooks: h.remove()
print("done", int(np.load(out + ".npz")["done"]), "/", len(G))
