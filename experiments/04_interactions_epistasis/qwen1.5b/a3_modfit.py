import sys, numpy as np, torch
sys.path.insert(0, '.')
from load import *
from epimodels import ModLiab
import qg
torch.set_num_threads(4)
M, Ln, V = load("q15_coarse_mix"), load("q15_coarse_lines"), load("q15_coarse_val")
lay = M["layer"]
t = "ref1_harm_D"; y = col(M, t)
N = len(y); fold = np.random.default_rng(0).permutation(N) % 5
def cv(make):
    p = np.zeros(N)
    for f in range(5):
        tr = fold != f; p[fold == f] = make().fit(M["G"][tr], y[tr]).predict(M["G"][fold == f])
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2), p
yl = col(Ln, t); tg = Ln["tags"]
depth = [i for i, s in enumerate(tg) if s.startswith(("lo|", "hi|"))]; singles = [i for i, s in enumerate(tg) if s.startswith(("ki|", "ko|"))]
yv = col(V, t); held = [i for i, s in enumerate(V["tags"]) if s.startswith("held")]; des = [i for i, s in enumerate(V["tags"]) if s.startswith(("on|", "off|"))]
base_r2, pb = cv(lambda: qg.Liability(lam=1e-4))
print(f"global liability CV R2 {base_r2:.4f}")
m0 = qg.Liability(lam=1e-4).fit(M["G"], y)
def ev(m, name):
    pl, pv = m.predict(Ln["G"]), m.predict(V["G"])
    mae = lambda a, b, idx: np.abs(a[idx] - b[idx]).mean()
    print(f"  {name:24s} depth-lines MAE {mae(yl, pl, depth):.3f} singles MAE {mae(yl, pl, singles):.3f} held MAE {mae(yv, pv, held):.3f} designed MAE {mae(yv, pv, des):.3f}")
ev(m0, "global")
for c in [4, 6, 8, 10, 12, 14]:
    mE = (lay <= c) & (lay >= 0)
    r2, _ = cv(lambda: ModLiab(mE))
    m = ModLiab(mE).fit(M["G"], y)
    print(f"cut {c:2d}: CV R2 {r2:.4f}  gamma {float(m.g):.3f}")
    ev(m, f"module c={c}")
