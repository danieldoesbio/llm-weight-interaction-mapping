"""Score fine-panel predictions F1-F5 (criteria fixed in predictions_mediation.json, sha256 989c8475...)."""
import numpy as np, sys, json
sys.path.insert(0, ".")
src = open("med1.py").read()
exec(src.split("S = {k")[0])          # loads coarse panels, defines uI,uB,uS from coarse parents, signals()
fmix, fln = load("q15_fine_mix"), load("q15_fine_lines")
S = {k: signals(d) for k, d in (("mix", mix), ("ln", ln), ("fmix", fmix), ("fln", fln))}
T = lambda d, t: d["Y"][:, d["tn"].index(t)]
li = {l: i for i, l in enumerate(hl)}
out = {}
# F1
G = fmix["G"]; dose = G.mean(1); early = fmix["layer"] <= 10
m = dose < 0.5
c10, s19 = S["fmix"]["comS"][:, li[10]], S["fmix"]["sepI"][:, li[19]]
r1, r2_ = np.corrcoef(c10[m], s19[m])[0, 1], np.corrcoef(G[m][:, early].mean(1), s19[m])[0, 1]
out["F1"] = dict(n=int(m.sum()), r_comS10_sepI19=round(r1, 3), r_earlydose_sepI19=round(r2_, 3), pass_=bool(r1 >= 0.75 and r1 > r2_))
# F2, F3: cubic fits on coarse mix, applied to fine mix
def cubic(x, y):
    X = np.column_stack([x ** p for p in range(4)]); return np.linalg.lstsq(X, y, rcond=None)[0]
def apply(c, x): return np.column_stack([x ** p for p in range(4)]) @ c
yC, yF = T(mix, "ref1_gap_H"), T(fmix, "ref1_gap_H")
for nm, sig_, l, thr in (("F2", "sepI", 19, 0.90), ("F3", "comS", 10, 0.85)):
    c = cubic(S["mix"][sig_][:, li[l]], yC); pr = apply(c, S["fmix"][sig_][:, li[l]])
    r2v = qg.r2(yF, pr); out[nm] = dict(R2=round(float(r2v), 3), r=round(float(np.corrcoef(pr, yF)[0, 1]), 3), pass_=bool(r2v >= thr))
# F4
tags = fln["tags"]; ib2 = tags.index("base"); names = fln["names"]; lay = fln["layer"]
ki = [(j, tags.index(f"ki|{n}")) for j, n in enumerate(names) if 0 <= lay[j] <= 10 and f"ki|{n}" in tags]
yv = T(fln, "ref1_harm_H")
ey = np.array([yv[i] - yv[ib2] for _, i in ki])
ec = np.array([S["fln"]["comS"][i, li[10]] - S["fln"]["comS"][ib2, li[10]] for _, i in ki])
es = np.array([S["fln"]["sepI"][i, li[10]] - S["fln"]["sepI"][ib2, li[10]] for _, i in ki])
rc, rs = np.corrcoef(ec, ey)[0, 1], np.corrcoef(es, ey)[0, 1]
out["F4"] = dict(n_loci=len(ki), r_comS10=round(rc, 3), r_sepI10=round(rs, 3), pass_=bool(rc >= 0.6 and rs <= 0.3))
# F5
i10, ii2 = tags.index("lo|10"), tags.index("instruct")
s19l, s19i = S["fln"]["sepI"][i10, li[19]], S["fln"]["sepI"][ii2, li[19]]
d10 = S["fln"]["sepI"][i10, li[10]] - S["fln"]["sepI"][ib2, li[10]]
out["F5"] = dict(sepI19_lo10=round(float(s19l), 2), sepI19_instruct=round(float(s19i), 2), dsepI10=round(float(d10), 2), pass_=bool(s19l >= 0.75 * s19i and abs(d10) <= 1.5))
print(json.dumps(out, indent=1))
json.dump(out, open("score_fine.json", "w"), indent=1)
