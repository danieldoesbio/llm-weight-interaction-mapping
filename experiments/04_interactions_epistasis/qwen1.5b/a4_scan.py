"""(1) Replicate module interaction on the independent 647-locus panel (1600 hybrids). (2) Linearized pair scan on residuals."""
import sys, numpy as np, torch, json
sys.path.insert(0, '.')
from load import *
from epimodels import ModLiab
import qg
torch.set_num_threads(4)
F = load("q15_fine_mix"); lay = F["layer"]
for t in ["ref1_harm_D", "ref1_harm_H"]:
    y = col(F, t); N = len(y); fold = np.random.default_rng(0).permutation(N) % 5
    def cv(make):
        p = np.zeros(N)
        for f in range(5):
            tr = fold != f; p[fold == f] = make().fit(F["G"][tr], y[tr]).predict(F["G"][fold == f])
        return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2), p
    r0, p0 = cv(lambda: qg.Liability(lam=1e-4))
    print(f"FINE {t} global CV R2 {r0:.4f} resid var {np.var(y-p0):.4f}", flush=True)
    for c in [8, 10, 12]:
        mE = (lay <= c) & (lay >= 0)
        r1, p1 = cv(lambda: ModLiab(mE)); m = ModLiab(mE).fit(F["G"], y)
        print(f"   module cut {c}: CV R2 {r1:.4f} resid var {np.var(y-p1):.4f} gamma {float(m.g.detach()):.2f}", flush=True)
