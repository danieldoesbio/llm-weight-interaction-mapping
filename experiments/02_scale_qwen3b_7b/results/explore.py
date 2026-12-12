"""EXPLORATORY (not pre-registered): alternative hybrid predictors, per size. usage: explore.py lines mix held [prefix]"""
import sys, numpy as np
sys.path.insert(0, "/home/user/scale"); import qg, xs
def load(p, prefix=""):
    z = np.load(p, allow_pickle=True); n = int(z["done"]); tn, Y = xs.scale_traits(z["R"][:n], [str(k) for k in z["keys"]])
    tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [f"r{i}" for i in range(n)]; keep = [i for i, t in enumerate(tags) if t.startswith(prefix)] if prefix else list(range(n))
    return dict(G=z["G"][:n][keep].astype(float), tn=tn, Y=Y[keep], tags=[tags[i] for i in keep])
Ln, M, H = load(sys.argv[1]), load(sys.argv[2]), load(sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "")
col = lambda D, t: D["Y"][:, D["tn"].index(t)]
par = lambda t: (col(Ln, t)[Ln["tags"].index("base")], col(Ln, t)[Ln["tags"].index("instruct")])
bD, iD = par("ref1_harm_D"); yM = (col(M, "ref1_harm_D") - bD) / (iD - bD)
bH, iH = par("ref1_harm_H"); obs = (col(H, "ref1_harm_H") - bH) / (iH - bH)
G, Gh = M["G"], H["G"]; d, dh = G.mean(1), Gh.mean(1)
mid = (dh >= .15) & (dh <= .85); nb = dh < .15; ni = dh > .85
def rep(name, p): print(f"{name:28s} all {np.abs(p-obs).mean():.3f} near_base {np.abs(p-obs)[nb].mean():.3f} mid {np.abs(p-obs)[mid].mean():.3f} near_inst {np.abs(p-obs)[ni].mean():.3f}")
pd_ = qg.Liability(tied=True).fit(G, yM).predict(Gh); rep("dose_only", pd_)
# dose spline + additive residual (ridge) : y = f(dose) + G b
B = lambda x: np.stack([x ** k for k in range(1, 6)], 1)
for lam in (3, 10, 30, 100):
    X = np.hstack([B(d), G]); Xh = np.hstack([B(dh), Gh])
    P = lam * np.eye(X.shape[1]); P[:5, :5] = 1e-6
    Xc = np.hstack([np.ones((len(X), 1)), X]); Pc = np.zeros((X.shape[1] + 1,) * 2); Pc[1:, 1:] = P
    b = np.linalg.solve(Xc.T @ Xc + Pc, Xc.T @ yM); rep(f"dose5 + additive lam{lam}", np.hstack([np.ones((len(Xh), 1)), Xh]) @ b)
# liability with stronger sparse / weaker priors
for lam in (-3e-3, -1e-2, 1e-2):
    rep(f"liability lam {lam}", qg.Liability(lam=lam).fit(G, yM).predict(Gh))
# single-index: ridge direction then isotonic-ish polynomial link
for lam in (10, 30):
    b0, b = qg.ridge_fit(G, yM, lam); z, zh = G @ b, Gh @ b
    c = np.polyfit(z, yM, 3); rep(f"single-index ridge{lam} cubic", np.polyval(c, zh))
# local ridge per dose band (train on mix rows in a widened band)
for lo, hi, m in ((0, .2, nb), (.1, .9, mid), (.8, 1, ni)):
    sel = (d >= lo) & (d <= hi); b0, b = qg.ridge_fit(G[sel], yM[sel], 10)
    print(f"  local ridge band [{lo},{hi}] n_train {sel.sum()} MAE {np.abs(b0 + Gh[m] @ b - obs[m]).mean():.3f}")
