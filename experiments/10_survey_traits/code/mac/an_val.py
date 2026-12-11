"""S12: ridge maps (87 loci + dose terms) fit on the mix panel predict held-out hybrids in the val panel (dose-partial).
Also hub table: per locus, number of traits whose ridge coefficient z (bootstrap) exceeds 3.
Usage: python an_val.py items.json survey_chat_mix.npz survey_chat_val.npz an_mix.json out.json"""
import json, sys, numpy as np
from svtraits import Traits
doc = json.load(open(sys.argv[1])); zm = np.load(sys.argv[2], allow_pickle=True); zv = np.load(sys.argv[3], allow_pickle=True)
am = json.load(open(sys.argv[4])); OUT = sys.argv[5]
T = Traits(doc, zm["keys"]); names = T.names; ok = np.array(am["rel"]) > 0.3
nm = int(zm["done"]); Gm = zm["G"][:nm].astype(float); Ym = T.scores(zm["R"][:nm], "chat")
nv = int(zv["done"]); tags = [str(t) for t in zv["tags"]][:nv]; Gv = zv["G"][:nv].astype(float); Yv = T.scores(zv["R"][:nv], "chat")
hv = np.array([t.startswith("held|") for t in tags])
def design(G):
    d = G.mean(1, keepdims=True); return np.c_[np.ones(len(G)), d, d ** 2, G]
def ridge(Xa, Y, lam):
    P = np.eye(Xa.shape[1]) * lam; P[:3, :3] = 0
    return np.linalg.solve(Xa.T @ Xa + P, Xa.T @ Y)
Xm, Xv = design(Gm), design(Gv[hv])
dose_only = lambda G: np.c_[np.ones(len(G)), G.mean(1), G.mean(1) ** 2]
res = {}
best = None
for lam in (1, 3, 10, 30, 100):
    # choose lambda by 5-fold CV on mix
    rng = np.random.default_rng(0); f = rng.integers(0, 5, nm); err = 0
    for k in range(5):
        W = ridge(Xm[f != k], Ym[f != k], lam); err += ((Xm[f == k] @ W - Ym[f == k]) ** 2).sum()
    if best is None or err < best[1]: best = (lam, err)
lam = best[0]; W = ridge(Xm, Ym, lam)
pred = Xv @ W; obs = Yv[hv]
D0 = dose_only(Gm); Wd = np.linalg.lstsq(D0, Ym, rcond=None)[0]; Dv = dose_only(Gv[hv])
pr, ob = pred - Dv @ Wd, obs - Dv @ Wd     # dose-partial
r = np.array([np.corrcoef(pr[:, j], ob[:, j])[0, 1] for j in range(len(names))])
print(f"S12 lambda {lam}; held-out n={hv.sum()}; median dose-partial r over reliable traits {np.nanmedian(r[ok]):.2f} (all {np.nanmedian(r):.2f})")
res.update(lam=lam, r=r.tolist(), median_reliable=float(np.nanmedian(r[ok])))
# raw r incl dose
rr = np.array([np.corrcoef(pred[:, j], obs[:, j])[0, 1] for j in range(len(names))])
print(f"    raw r (with dose) median {np.nanmedian(rr[ok]):.2f}")
# bootstrap hub table
B = 50; rng = np.random.default_rng(1); Ws = []
for b in range(B):
    ix = rng.integers(0, nm, nm); Ws.append(ridge(Xm[ix], Ym[ix], lam)[3:])
Ws = np.array(Ws); z = W[3:] / (Ws.std(0) + 1e-9)
lnames = [str(x) for x in zm["names"]]
hub = (np.abs(z[:, ok]) > 3).sum(1)
o = np.argsort(-hub)
print("hub loci (mix ridge, |z|>3 on reliable traits):", [(lnames[i], int(hub[i])) for i in o[:15]])
res.update(hub=[(lnames[i], int(hub[i])) for i in o], z=z.round(2).tolist(), W=W[3:].round(4).tolist(), loci=lnames)
# loci driving the general factors: ridge of PC1/PC2 scores (dose-partial, reliable traits) on loci, bootstrap z
D0m = dose_only(Gm); Fm = Ym - D0m @ np.linalg.lstsq(D0m, Ym, rcond=None)[0]
idx = np.where(ok)[0]; Z = (Fm[:, idx] - Fm[:, idx].mean(0)) / Fm[:, idx].std(0)
U, sv, Vt = np.linalg.svd(Z, full_matrices=False); Vt[0] *= np.sign(Vt[0].sum())
for k in range(2):
    y = (Z @ Vt[k])[:, None]; w = ridge(Xm, y, lam)[3:, 0]
    wb = np.array([ridge(Xm[ix], y[ix], lam)[3:, 0] for ix in [rng.integers(0, nm, nm) for _ in range(B)]])
    zz = w / (wb.std(0) + 1e-9); oo = np.argsort(-np.abs(zz))
    print(f"PC{k + 1} loci (ridge coef, bootstrap z):", ", ".join(f"{lnames[i]}:{w[i]:+.2f}(z{zz[i]:+.1f})" for i in oo[:12]))
    res[f"pc{k + 1}_loci"] = dict(w=w.round(4).tolist(), z=zz.round(2).tolist())
json.dump(res, open(OUT, "w"))
