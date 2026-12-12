import sys, json, numpy as np, torch
sys.argv=['x','items.json','/home/user/cache/windows.pt','/home/user/cache','/home/user/work/pairs','/tmp/vt']
src=open('vigor.py').read().split("for a, b in todo:")[0]; exec(src)
def tf_exact(model, tok, task, bos, n=40):
    """teacher-forced: prompt + gold answer in one uncached forward; exact if argmax at every answer position = gold"""
    P, its = build(tok, task, None, bos); hits = []
    for p, it in list(zip(P, its))[:n]:
        ans = tok((" " if task != "ARITH" else " ") + it["answer"], add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p + ans]); ok = True
        for k in range(len(ans)):
            lg = model.logits_last(ids[:, :len(p) + k], None if model.D is None else model.R.run_layers(ids[:, :2], None, 0, model.j)[:, 1])
            if lg.argmax(-1).item() != ans[k]: ok = False; break
        hits.append(float(ok))
    return np.mean(hits)
def consistency(model, tok, task, bos, n=20):
    """greedy (step by step, full recompute) vs one full forward over prompt+generated: same argmax at every generated position?"""
    P, its = build(tok, task, None, bos); P = P[:n]; mx = its[0]["max_new"]
    gens = model.generate(P, mx); agree = 0
    for p, g in zip(P, gens):
        ids = torch.tensor([p + g]); fs = None if model.D is None else model.R.run_layers(ids[:, :2], None, 0, model.j)[:, 1]
        if model.D is None:
            _, lg, _ = model.R.trace(ids)
        else:
            h = model.m(model.D.run_layers(ids, None, 0, model.i)); h[:, 0] = model.bosR; h[:, 1] = fs
            lg = model.R.head(model.R.run_layers(ids, h, model.j, model.R.L))
        pred = lg[0, len(p) - 1:len(p) - 1 + len(g)].argmax(-1).tolist()
        agree += pred == g
    return agree / len(P)
for dn, rn, i, j in [("pythia-160m", "pythia-160m-seed1", 6, 5), ("gpt2", "gpt-neo-125m", 6, 5), ("SmolLM-135M", "SmolLM2-135M", 15, 14)]:
    D = GenericParent(path(dn)); R = GenericParent(path(rn)); cD = C(dn); cR = C(rn); tok = R.tok; bos = int(W["ids"][rn][0, 0])
    mp = xs.fit_map(cD["fit"][i, :8000], cR["fit"][j, :8000], "robust")
    ch = Chimera(D, R, i, j, mp, cR["bos"][j]); par = Chimera(None, R)
    # HF cached generate for the parent vs our loop
    P, its = build(tok, "COPY", None, bos)
    hf = [R.model.generate(torch.tensor([p]).to(R.model.device), max_new_tokens=5, do_sample=False)[0, len(p):].tolist() for p in P[:20]]
    ours = par.generate(P[:20], 5)
    print(dn, "->", rn, f"i={i} j={j}", "parent HF-cached == our loop:", sum(a == b for a, b in zip(hf, ours)), "/20", flush=True)
    for task in ("COPY", "CAPITAL", "ARITH"):
        print(f"  {task}: parent TF {tf_exact(par, tok, task, bos):.2f} | chimera TF {tf_exact(ch, tok, task, bos):.2f} | chimera greedy-vs-fullforward consistency {consistency(ch, tok, task, bos):.2f}", flush=True)
