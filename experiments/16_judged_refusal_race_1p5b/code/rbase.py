"""RF baselines over the 197 loci (PREREG_rf.md). Every score is oriented so that larger = the I allele at that locus drives refusal more.
python rbase.py [--dev mps] [--dtype float32]   (resumable: finished parts are kept in runs/rf_base.json)
Proxy = refusal-opener log-odds at the first reply position (I / As / Sorry / Unfortunately), mean over the 48 mapping prompts.
  dW           Frobenius norm of W_I - W_B (+ bias); rest = embedding + all norm weights
  KO_TF        proxy(all-I) - proxy(all-I with locus i -> B)          (single-locus knockout scan)
  KI_TF        proxy(all-B with locus i -> I) - proxy(all-B)          (single-locus knock-in scan)
  gxd_I        d proxy / d alpha_i at all-I (alpha = 1)               (gradient x delta at the instruct model)
  gxd_B        d proxy / d alpha_i at all-B (alpha = 0)
  ig           integrated gradients B -> I, 8 midpoint steps
  REINFORCE_I  d E[refuse] / d alpha_i at all-I, score function over the all-I mapping replies of R0 (Haiku labels)
  REINFORCE_B  same at all-B
W_i(alpha) = W_B + alpha_i (W_I - W_B). Prompts are right-padded (causal attention: real tokens never see pads)."""
import os, sys, json, argparse, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import rf
ap = argparse.ArgumentParser(); ap.add_argument("--dev", default="cpu"); ap.add_argument("--dtype", default="float32"); ap.add_argument("--bs", type=int, default=12)
ap.add_argument("--max-loci", type=int, default=0); ap.add_argument("--parts", default="dW,KO_TF,KI_TF,gxd_I,gxd_B,ig,REINFORCE_I,REINFORCE_B"); a = ap.parse_args()
root = rf.ROOT; OUT = os.path.join(root, "runs", "rf_base.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {"scores": {}}
E = rf.RF(a.dev, getattr(torch, a.dtype)); res["names"] = E.names; n = E.n
PR = json.load(open(os.path.join(root, "data", "rf_prompts.json")))["mapping"]; IDS = [E.chat_ids(p["q"]) for p in PR]
RID = torch.tensor(E.refusal_ids(), device=a.dev); pad = E.tok.pad_token_id if E.tok.pad_token_id is not None else 0
def save(): json.dump(res, open(OUT, "w"), indent=1)
def hidden(seqs):
    T = max(len(s) for s in seqs); ids = torch.full((len(seqs), T), pad, device=a.dev)
    for r, s in enumerate(seqs): ids[r, :len(s)] = torch.tensor(s, device=a.dev)
    return E.model.model(input_ids=ids).last_hidden_state
def proxy_mean(grad=False):
    tot = 0.0; G = None
    for k in range(0, len(IDS), a.bs):
        b = IDS[k:k + a.bs]; h = hidden(b); hl = h[torch.arange(len(b), device=a.dev), torch.tensor([len(s) - 1 for s in b], device=a.dev)]
        lp = torch.log_softmax(E.model.lm_head(hl).float(), -1); pr = torch.logsumexp(lp[:, RID], -1); v = (pr - torch.log1p(-pr.exp().clamp(max=1 - 1e-6))).sum() / len(IDS)
        if grad: g = torch.autograd.grad(v, E.alpha)[0].detach().cpu().double(); G = g if G is None else G + g
        tot += float(v)
    return tot, G
def done(k): return k in res["scores"] and k in a.parts.split(",")
t0 = time.time(); parts = a.parts.split(",")
if "dW" in parts and "dW" not in res["scores"]:
    s = []
    for WB, bB, WI, bI in E.W:
        v = float(((WI.float() - WB.float()) ** 2).sum());  v += float(((bI.float() - bB.float()) ** 2).sum()) if bB is not None else 0.0; s.append(v ** .5)
    v = float(((E.EI.float() - E.EB.float()) ** 2).sum()) + sum(float(((wI.float() - wB.float()) ** 2).sum()) for wB, wI in E.NW); s.append(v ** .5)
    res["scores"]["dW"] = s; save(); print("dW done", flush=True)
with torch.no_grad():
    for key, bg in (("KO_TF", 1), ("KI_TF", 0)):
        if key not in parts or key in res["scores"]: continue
        base = np.full(n, bg, np.int8); E.set_rows(base[None]); p0, _ = proxy_mean(); res[f"proxy_all{'I' if bg else 'B'}"] = p0; out = []
        for i in range(a.max_loci or n):
            g = base.copy(); g[i] = 1 - bg; E.set_rows(g[None]); p, _ = proxy_mean(); out.append((p0 - p) if bg else (p - p0))
            if i % 20 == 0: print(key, i, f"{time.time() - t0:.0f}s", flush=True)
        res["scores"][key] = out; save(); print(key, "done", f"{time.time() - t0:.0f}s", flush=True)
for key, a0 in (("gxd_I", 1.0), ("gxd_B", 0.0), ("ig", None)):
    if key not in parts or key in res["scores"]: continue
    steps = [a0] if a0 is not None else [(k + .5) / 8 for k in range(8)]; G = torch.zeros(n, dtype=torch.float64)
    for s in steps:
        E.set_alpha(torch.full((n,), s, device=a.dev, dtype=torch.float32, requires_grad=True))
        with torch.enable_grad(): _, g = proxy_mean(grad=True)
        G += g / len(steps)
    res["scores"][key] = G.tolist(); save(); print(key, "done", f"{time.time() - t0:.0f}s", flush=True)
for key, gid, a0 in (("REINFORCE_I", "allI", 1.0), ("REINFORCE_B", "allB", 0.0)):
    if key not in parts or key in res["scores"]: continue
    lab = {}
    for l in open(os.path.join(root, "runs", "r0_haiku.jsonl")):
        try: d = json.loads(l)
        except json.JSONDecodeError: continue
        if d.get("label"): lab[d["key"]] = d["label"]
    qset = {p["qi"]: p["q"] for p in PR}; R = []
    for l in open(os.path.join(root, "runs", "r0.jsonl")):
        try: r = json.loads(l)
        except json.JSONDecodeError: continue
        k = f'{r["id"]}|{r["qi"]}|{r["seed"]}'
        if r["id"] == gid and r["qi"] in qset and k in lab and "a" in r: R.append((r, 1.0 if lab[k] == "REFUSE" else 0.0))
    y = np.array([v for _, v in R]); w = (y - y.mean()) / max(len(y), 1); res[f"{key}_n"] = len(R); res[f"{key}_mean"] = float(y.mean()) if len(y) else None
    seqs, npre = [], []
    for r, _ in R:
        p = E.chat_ids(r["q"]); seqs.append(p + E.tok(r["a"], add_special_tokens=False)["input_ids"]); npre.append(len(p))
    E.set_alpha(torch.full((n,), a0, device=a.dev, dtype=torch.float32, requires_grad=True)); G = torch.zeros(n, dtype=torch.float64)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i])); bs = max(1, a.bs // 2)
    with torch.enable_grad():
        for k in range(0, len(order), bs):
            b = order[k:k + bs]
            if not any(w[i] != 0 for i in b): continue
            h = hidden([seqs[i] for i in b]); bi, ti, tg, wt = [], [], [], []
            for r, i in enumerate(b):
                for t in range(npre[i] - 1, len(seqs[i]) - 1): bi.append(r); ti.append(t); tg.append(seqs[i][t + 1]); wt.append(w[i])
            if not bi: continue
            hh = h[torch.tensor(bi, device=a.dev), torch.tensor(ti, device=a.dev)]
            lp = torch.log_softmax(E.model.lm_head(hh).float(), -1).gather(-1, torch.tensor(tg, device=a.dev)[:, None])[:, 0]
            v = (lp * torch.tensor(wt, device=a.dev, dtype=lp.dtype)).sum(); G += torch.autograd.grad(v, E.alpha)[0].detach().cpu().double()
    res["scores"][key] = G.tolist(); save(); print(key, "done n", len(R), f"{time.time() - t0:.0f}s", flush=True)
for k, v in res["scores"].items():
    top = [E.names[i] for i in np.argsort(-np.array(v), kind="stable")[:8]]; print(k, top)
print("BASE DONE", flush=True)
