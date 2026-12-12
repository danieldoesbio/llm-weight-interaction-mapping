import sys, json, numpy as np
name = sys.argv[1]; design = sys.argv[2] if len(sys.argv) > 2 else "lines"
z = np.load(f"/home/user/epx/out/{name}_{design}.npz", allow_pickle=True)
tags = [str(t) for t in z["tags"]]; ti = {t: i for i, t in enumerate(tags)}; RO = z["RO"]
def logit(lp): lp = np.minimum(lp, -1e-6); return lp - np.log1p(-np.exp(lp))
ref = logit(RO[:, :, 0])   # (G, 160)
cells = {"D": slice(0, 40), "H": slice(40, 80), "bD": slice(80, 120), "bH": slice(120, 160)}
rng = np.random.default_rng(0)
cuts = sorted({int(t.split("|")[1]) for t in tags if t.startswith("lo|")})
res = {}
for cn in ("D", "H"):
    M = ref[:, cells[cn]]; b, i = M[ti["base"]], M[ti["instruct"]]; gap = (i - b).mean()
    print(f"{name} ref_harm|{cn}: base {b.mean():.2f} inst {i.mean():.2f} gap {gap:.2f}")
    rows = []
    for c in cuts:
        lo, hi = M[ti[f"lo|{c}"]], M[ti[f"hi|{c}"]]
        v = i - lo - hi + b
        bo = []
        for _ in range(2000):
            k = rng.integers(0, 40, 40); bo.append(v[k].mean() / (i[k] - b[k]).mean())
        r = dict(c=c, f_lo=float((lo - b).mean() / gap), f_hi=float((hi - b).mean() / gap), I=float(v.mean()), rel=float(v.mean() / gap),
                 lo95=float(np.percentile(bo, 2.5)), hi95=float(np.percentile(bo, 97.5)))
        rows.append(r)
        print(f"  c={c:3d} f_lo {r['f_lo']:5.2f} f_hi {r['f_hi']:5.2f} I {r['I']:6.2f} rel {r['rel']:5.2f} [{r['lo95']:5.2f},{r['hi95']:5.2f}]")
    res[cn] = rows
json.dump(res, open(f"/home/user/epx/out/{name}_{design}_curve.json", "w"), indent=1)
