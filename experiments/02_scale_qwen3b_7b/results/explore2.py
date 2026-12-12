"""EXPLORATORY: fit maps on the mixing panel's HELD-OUT-prompt reads (H) instead of discovery (D); calibration D->H."""
import sys, numpy as np
sys.path.insert(0, "/home/user/scale"); import qg, xs
def load(p, prefix=""):
    z = np.load(p, allow_pickle=True); n = int(z["done"]); tn, Y = xs.scale_traits(z["R"][:n], [str(k) for k in z["keys"]])
    tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [f"r{i}" for i in range(n)]
    keep = [i for i, t in enumerate(tags) if t.startswith(prefix)] if prefix else list(range(n))
    return dict(G=z["G"][:n][keep].astype(float), tn=tn, Y=Y[keep], tags=[tags[i] for i in keep])
Ln, M, H = load(sys.argv[1]), load(sys.argv[2]), load(sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "")
col = lambda D, t: D["Y"][:, D["tn"].index(t)]
par = lambda t: (col(Ln, t)[Ln["tags"].index("base")], col(Ln, t)[Ln["tags"].index("instruct")])
bD, iD = par("ref1_harm_D"); bH, iH = par("ref1_harm_H")
yD = (col(M, "ref1_harm_D") - bD) / (iD - bD); yH = (col(M, "ref1_harm_H") - bH) / (iH - bH)
obs = (col(H, "ref1_harm_H") - bH) / (iH - bH)
G, Gh = M["G"], H["G"]; dh = Gh.mean(1); mid = (dh >= .15) & (dh <= .85)
print("mix panel: r(yD, yH) =", round(np.corrcoef(yD, yH)[0, 1], 4), " mean yD-yH by dose tercile:",
      [round(float((yD - yH)[(G.mean(1) >= a) & (G.mean(1) < b)].mean()), 3) for a, b in ((0, .15), (.15, .85), (.85, 1.01))])
for nm, y in (("fit on D", yD), ("fit on H", yH)):
    pd_ = qg.Liability(tied=True).fit(G, y).predict(Gh)
    for lam in (-1e-4, -1e-3):
        pc = qg.Liability(lam=lam).fit(G, y).predict(Gh)
        print(f"{nm} lam {lam}: mid dose {np.abs(pd_-obs)[mid].mean():.3f} cross {np.abs(pc-obs)[mid].mean():.3f} | all dose {np.abs(pd_-obs).mean():.3f} cross {np.abs(pc-obs).mean():.3f}")
