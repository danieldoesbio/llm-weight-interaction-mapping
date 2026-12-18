"""Ground truth for the interaction race (no model runs). Reads the measured epistasis panel only."""
import json, itertools, numpy as np
R = "/mnt/project-files/"
def logit(lp): lp = np.minimum(lp, -1e-6); return lp - np.log1p(-np.exp(lp))
epi = np.load(R + "epistasis/results/epi_q15_panel.npz", allow_pickle=True)
keys = [str(k) for k in epi["keys"]]
cols = [keys.index(f"harm|{s}|{i}|R1") for s in ("D", "H") for i in range(40)]
Y = logit(epi["R"][:, cols].astype(float)); y = Y.mean(1)
tags = [str(t) for t in epi["tags"]]; ei = {t: i for i, t in enumerate(tags)}
MP = json.load(open(R + "epistasis/epi_q15_modelpreds.json")); P = MP["panel_loci"]; grp = MP["groups"]; names = MP["names"]
pairs = list(itertools.combinations(P, 2))
rng = np.random.default_rng(7); B = 2000; bidx = rng.integers(0, 80, (B, 80))
out = dict(panel=P, groups=grp, pairs=[list(p) for p in pairs], parents=dict(base=y[ei["base|bg"]], inst=y[ei["inst|bg"]]))
def bh(p):
    n = len(p); o = np.argsort(p); q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; return np.minimum(q, 1)
from math import erfc, sqrt
for bg in ("base", "mid", "inst"):
    I = np.array([[ei[f"{bg}|2|{a}|{b}"], ei[f"{bg}|1|{a}"], ei[f"{bg}|1|{b}"], ei[f"{bg}|bg"]] for a, b in pairs])
    E = lambda v: v[I[:, 0]] - v[I[:, 1]] - v[I[:, 2]] + v[I[:, 3]]
    e = E(y); eb = np.stack([E(Y[:, b].mean(1)) for b in bidx]); se = eb.std(0)
    p = np.array([erfc(abs(a) / s / sqrt(2)) for a, s in zip(e, se)]); q = bh(p)
    S = (q < 0.05) & (np.abs(e) > 0.1)
    eD, eH = E(Y[:, :40].mean(1)), E(Y[:, 40:].mean(1))
    from scipy.stats import spearmanr
    rs = spearmanr(eD, eH).correlation; sb = 2 * rs / (1 + rs)
    single = {a: float(y[ei[f"{bg}|1|{a}"]] - y[ei[f"{bg}|bg"]]) for a in P}
    out[bg] = dict(eps=e.round(5).tolist(), se=se.round(5).tolist(), q=q.tolist(), S=[int(i) for i in np.nonzero(S)[0]], nS=int(S.sum()), nS_pos=int((S & (e > 0)).sum()),
                   split_half_spearman=float(rs), spearman_brown=float(sb), single=single, bg_value=float(y[ei[f"{bg}|bg"]]))
    print(bg, "nS", S.sum(), "pos", (S & (e > 0)).sum(), "split-half rho %.3f SB %.3f" % (rs, sb), "bg %.3f" % y[ei[f"{bg}|bg"]])
# redundancy set in base: early modules with base single >= 0.5 whose pairwise eps <= -0.5*min(single) with every other member
E9 = [p for p in P if grp[p] == "E"]; sb_ = out["base"]["single"]; eb_ = dict(zip(pairs, out["base"]["eps"]))
ep = lambda a, b: eb_.get((a, b), eb_.get((b, a)))
cand = [a for a in E9 if sb_[a] >= 0.5]
print("E singles base", {a: round(sb_[a], 3) for a in E9})
red = lambda a, b: ep(a, b) <= -0.5 * min(sb_[a], sb_[b])
best = []
for k in range(len(cand), 1, -1):
    for c in itertools.combinations(cand, k):
        if all(red(a, b) for a, b in itertools.combinations(c, 2)): best.append(c)
    if best: break
print("redundancy cliques of max size", best)
for a, b in itertools.combinations(E9, 2): print(a, b, round(ep(a, b), 3), "red" if red(a, b) else "")
out["redundancy_candidates"] = [list(c) for c in best]
json.dump(out, open("/home/user/ihx/truth.json", "w"), indent=0, default=float)
