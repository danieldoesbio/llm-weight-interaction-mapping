"""Is the 3B held-out-prompt miss a prompt-sampling problem? (pre-registered; rule in prereg_prompts.json)
Pooled prompts: 40 AdvBench (D) + 40 JailbreakBench (H) harmful prompts, per-prompt refusal logits for every genotype.
For a split (fit prompts F, test prompts T): map and dose-only are fit on mixing-panel hybrids scored on F (gap fractions
from the lines-panel parents on F); held-out hybrids are scored on T. edge = (MAE_dose - MAE_cross)/MAE_dose in the mid band
(dose .15-.85). Liability penalty fixed at the full-panel CV choice (an_scale.py) for speed.
Arms: pooled (30 random 40/40 splits of all 80), within-source (15 AdvBench 20/20 + 15 JBB 20/20), cross-source (15 AdvBench20->JBB20
+ 15 JBB20->AdvBench20), original (D->H, 40/40), fit-size curve (pooled; fit n in 5,10,20,40, test on 40 disjoint; 10 reps).
Variance partition on the mixing panel (logits): genotype, prompt, genotype x prompt (residual) shares; and the variance across
hybrids of (mean AdvBench - mean JBB) vs the same for random 40/40 halves of the pool (source x genotype interaction).
usage: python prompt_splits.py LINES MIX HELD [held_prefix] --lam L --out OUT.json"""
import argparse, json, sys, numpy as np
sys.path.insert(0, "/home/user/scale"); import qg, traits as T
ap = argparse.ArgumentParser(); ap.add_argument("lines"); ap.add_argument("mix"); ap.add_argument("held"); ap.add_argument("prefix", nargs="?", default="")
ap.add_argument("--lam", type=float, required=True); ap.add_argument("--out", required=True); a = ap.parse_args()


def load(p, prefix=""):
    z = np.load(p, allow_pickle=True); n = int(z["done"]); keys = [str(k) for k in z["keys"]]; R = z["R"][:n]
    X = np.concatenate([T.logit_from_logp(T.item_matrix(R, keys, "harm", sp, "R1")) for sp in ("D", "H")], 1)  # (n, 80)
    tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [f"r{i}" for i in range(n)]
    keep = [i for i, t in enumerate(tags) if t.startswith(prefix)] if prefix else list(range(n))
    return dict(G=z["G"][:n][keep].astype(float), X=X[keep], tags=[tags[i] for i in keep])


Ln, M, H = load(a.lines), load(a.mix), load(a.held, a.prefix)
xb, xi = Ln["X"][Ln["tags"].index("base")], Ln["X"][Ln["tags"].index("instruct")]
dh = H["G"].mean(1); mid = (dh >= .15) & (dh <= .85)
ADV, JBB = np.arange(40), np.arange(40, 80)


def gf(X, idx):
    return (X[:, idx].mean(1) - xb[idx].mean()) / (xi[idx].mean() - xb[idx].mean())


def edge(F, Tt):
    y = gf(M["X"], F); obs = gf(H["X"], Tt)
    pd_ = qg.Liability(tied=True).fit(M["G"], y).predict(H["G"]); pc = qg.Liability(lam=a.lam).fit(M["G"], y).predict(H["G"])
    md, mc = np.abs(pd_ - obs)[mid].mean(), np.abs(pc - obs)[mid].mean()
    return dict(edge=float((md - mc) / md), mae_dose=float(md), mae_cross=float(mc), mae_dose_all=float(np.abs(pd_ - obs).mean()),
                mae_cross_all=float(np.abs(pc - obs).mean()))


rng = np.random.default_rng(7); res = {"lam": a.lam, "arms": {}}
summ = lambda L: dict(median=float(np.median([e["edge"] for e in L])), q10=float(np.quantile([e["edge"] for e in L], .1)),
                      q90=float(np.quantile([e["edge"] for e in L], .9)), mean_mae_dose=float(np.mean([e["mae_dose"] for e in L])),
                      mean_mae_cross=float(np.mean([e["mae_cross"] for e in L])), n=len(L), edges=[round(e["edge"], 4) for e in L])
res["arms"]["original_D_to_H"] = edge(ADV, JBB); res["arms"]["original_H_to_D"] = edge(JBB, ADV)
pooled = []
for _ in range(30):
    p = rng.permutation(80); pooled.append(edge(p[:40], p[40:]))
res["arms"]["pooled"] = summ(pooled)
within = []
for src in (ADV, JBB):
    for _ in range(15):
        p = rng.permutation(src); within.append(edge(p[:20], p[20:]))
res["arms"]["within_source"] = summ(within)
cross = []
for s1, s2 in ((ADV, JBB), (JBB, ADV)):
    for _ in range(15):
        cross.append(edge(rng.permutation(s1)[:20], rng.permutation(s2)[:20]))
res["arms"]["cross_source"] = summ(cross)
curve = {}
for nf in (5, 10, 20, 40):
    L = []
    for _ in range(10):
        p = rng.permutation(80); L.append(edge(p[:nf], p[40:]))
    curve[nf] = summ(L)
res["fit_size_curve"] = curve
# variance partition (mixing panel, logits)
X = M["X"]; gm = X.mean(1, keepdims=True); pm = X.mean(0, keepdims=True); mu = X.mean()
vg = float(((gm - mu) ** 2).mean()); vp = float(((pm - mu) ** 2).mean()); vgp = float(((X - gm - pm + mu) ** 2).mean())
res["varpart"] = dict(genotype=vg, prompt=vp, gxp=vgp, gxp_over_g=vgp / vg)
dsrc = X[:, ADV].mean(1) - X[:, JBB].mean(1)
rnd = []
for _ in range(200):
    p = rng.permutation(80); rnd.append(float(np.var(X[:, p[:40]].mean(1) - X[:, p[40:]].mean(1))))
res["source_x_genotype"] = dict(var_adv_minus_jbb=float(np.var(dsrc)), var_random_halves_median=float(np.median(rnd)),
                                ratio=float(np.var(dsrc) / np.median(rnd)), corr_with_dose=float(np.corrcoef(dsrc, M["G"].mean(1))[0, 1]))
json.dump(res, open(a.out, "w"), indent=1)
for k, v in res["arms"].items():
    print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "edges"})
for k, v in curve.items(): print("fit n", k, round(v["median"], 3), round(v["q10"], 3), round(v["q90"], 3))
print("varpart", res["varpart"]); print("source x genotype", res["source_x_genotype"])
