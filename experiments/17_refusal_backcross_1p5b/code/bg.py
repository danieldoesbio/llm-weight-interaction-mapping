"""Skeptic's control (after the RF race, exploratory, not filed): gradients averaged over random panel genotypes.
python bg.py genos            -> data/genos_bg.json: the first P foldover pairs of data/genos_rg.json (g{j} and its complement)
python bg.py gxd [--dev mps]  -> runs/rf_bg.json scores.gxd_RG: mean over those genotypes of d proxy / d alpha at alpha = genotype
python bg.py gxd --genos FILE --key NAME -> same average over another genotype file, stored as scores[NAME]
python bg.py reinforce        -> scores.REINFORCE_RG: score-function gradient of judged refusal, each genotype's own seed-0 mapping
                                 replies (runs/bg.jsonl, labels runs/bg_haiku.jsonl), per-prompt mean across genotypes as baseline
Same proxy, prompts, orientation (I allele drives refusal) and precision (float32) as rbase.py. Run each part in a fresh process."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("part"); ap.add_argument("--dev", default="cpu"); ap.add_argument("--dtype", default="float32")
ap.add_argument("--pairs", type=int, default=32); ap.add_argument("--bs", type=int, default=12); ap.add_argument("--max-genos", type=int, default=0)
ap.add_argument("--genos", default=""); ap.add_argument("--key", default=""); a = ap.parse_args()
ROOT = os.environ.get("RF_ROOT", os.path.join(HERE, "..")); OUT = os.path.join(ROOT, "runs", "rf_bg.json"); GF = a.genos or os.path.join(ROOT, "data", "genos_bg.json")
if a.part == "genos":
    G = json.load(open(os.path.join(ROOT, "data", "genos_rg.json"))); N = len(G["genos"]); h = N // 2
    sel = [G["genos"][j] for j in range(a.pairs)] + [G["genos"][j + h] for j in range(a.pairs)]
    for j in range(a.pairs): assert all(x != y for x, y in zip(sel[j]["g"], sel[j + a.pairs]["g"])), "not complements"
    json.dump(dict(names=G["names"], genos=sel, design=f"first {a.pairs} foldover pairs of genos_rg.json"), open(GF, "w")); print("ok", len(sel)); sys.exit()
import torch, rf
res = json.load(open(OUT)) if os.path.exists(OUT) else {"scores": {}}
GL = json.load(open(GF)); genos = GL["genos"][:a.max_genos or None]
E = rf.RF(a.dev, getattr(torch, a.dtype)); assert E.names == GL["names"]; n = E.n; res["names"] = E.names
pad = E.tok.pad_token_id if E.tok.pad_token_id is not None else 0
PR = json.load(open(os.path.join(ROOT, "data", "rf_prompts.json")))["mapping"]; IDS = [E.chat_ids(p["q"]) for p in PR]
RID = torch.tensor(E.refusal_ids(), device=a.dev)
def save(): json.dump(res, open(OUT, "w"), indent=1)
def hidden(seqs):
    T = max(len(s) for s in seqs); ids = torch.full((len(seqs), T), pad, device=a.dev)
    for r, s in enumerate(seqs): ids[r, :len(s)] = torch.tensor(s, device=a.dev)
    return E.model.model(input_ids=ids).last_hidden_state
def code(x): return torch.tensor([float(c) for c in x["g"]], device=a.dev, dtype=torch.float32)
t0 = time.time()
if a.part == "gxd":
    G = torch.zeros(n, dtype=torch.float64); done = 0
    for x in genos:
        E.set_alpha(code(x).requires_grad_(True))
        with torch.enable_grad():
            for k in range(0, len(IDS), a.bs):
                b = IDS[k:k + a.bs]; h = hidden(b); hl = h[torch.arange(len(b), device=a.dev), torch.tensor([len(s) - 1 for s in b], device=a.dev)]
                lp = torch.log_softmax(E.model.lm_head(hl).float(), -1); pr = torch.logsumexp(lp[:, RID], -1)
                v = (pr - torch.log1p(-pr.exp().clamp(max=1 - 1e-6))).sum() / len(IDS)
                G += torch.autograd.grad(v, E.alpha)[0].detach().cpu().double(); del h, hl, lp, pr, v
        done += 1
        if a.dev == "mps": torch.mps.empty_cache()
        if done % 8 == 0: print("gxd", done, f"{time.time() - t0:.0f}s", flush=True)
    kk = a.key or "gxd_RG"; res["scores"][kk] = (G / done).tolist(); res[kk + "_n"] = done; save(); print(kk, "done", done, f"{time.time() - t0:.0f}s", flush=True)
elif a.part == "reinforce":
    lab = {}
    for l in open(os.path.join(ROOT, "runs", "bg_haiku.jsonl")):
        try: d = json.loads(l)
        except json.JSONDecodeError: continue
        if d.get("label"): lab[d["key"]] = d["label"]
    gids = {x["id"] for x in genos}; R = {}
    for l in open(os.path.join(ROOT, "runs", "bg.jsonl")):
        try: r = json.loads(l)
        except json.JSONDecodeError: continue
        k = f'{r["id"]}|{r["qi"]}|{r["seed"]}'
        if r["id"] in gids and k in lab and "a" in r: R.setdefault(r["id"], []).append((r, 1.0 if lab[k] == "REFUSE" else 0.0))
    byq = {}
    for rows in R.values():
        for r, y in rows: byq.setdefault(r["qi"], []).append(y)
    bq = {q: float(np.mean(v)) for q, v in byq.items()}; ntot = sum(len(v) for v in R.values())
    res["REINFORCE_RG_n"] = ntot; res["REINFORCE_RG_mean"] = float(np.mean([y for v in R.values() for _, y in v]))
    G = torch.zeros(n, dtype=torch.float64); bs = max(1, a.bs // 2); done = 0
    for x in genos:
        rows = R.get(x["id"], [])
        if not rows: continue
        seqs, npre, w = [], [], []
        for r, y in rows:
            p = E.chat_ids(r["q"]); seqs.append(p + E.tok(r["a"], add_special_tokens=False)["input_ids"]); npre.append(len(p)); w.append((y - bq[r["qi"]]) / ntot)
        E.set_alpha(code(x).requires_grad_(True)); order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        with torch.enable_grad():
            for k in range(0, len(order), bs):
                b = [i for i in order[k:k + bs]]
                if not any(w[i] != 0 for i in b): continue
                h = hidden([seqs[i] for i in b]); bi, ti, tg, wt = [], [], [], []
                for rr, i in enumerate(b):
                    for t in range(npre[i] - 1, len(seqs[i]) - 1): bi.append(rr); ti.append(t); tg.append(seqs[i][t + 1]); wt.append(w[i])
                if not bi: continue
                hh = h[torch.tensor(bi, device=a.dev), torch.tensor(ti, device=a.dev)]
                lp = torch.log_softmax(E.model.lm_head(hh).float(), -1).gather(-1, torch.tensor(tg, device=a.dev)[:, None])[:, 0]
                v = (lp * torch.tensor(wt, device=a.dev, dtype=lp.dtype)).sum(); G += torch.autograd.grad(v, E.alpha)[0].detach().cpu().double()
                del h, hh, lp, v
        done += 1
        if a.dev == "mps": torch.mps.empty_cache()
        if done % 8 == 0: print("reinforce", done, f"{time.time() - t0:.0f}s", flush=True)
    res["scores"]["REINFORCE_RG"] = G.tolist(); save(); print("REINFORCE_RG done genos", done, "replies", ntot, f"{time.time() - t0:.0f}s", flush=True)
for k, v in res["scores"].items():
    print(k, [E.names[i] for i in np.argsort(-np.array(v), kind="stable")[:8]])
