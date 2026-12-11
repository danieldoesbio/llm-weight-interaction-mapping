"""Flexible link (cubic latent) with and without early x late term; random-split control; evaluate OOD on depth lines + designed sets."""
import sys, numpy as np, torch
sys.path.insert(0, '.')
from load import *
import qg
torch.set_num_threads(4)
class FM:
    def __init__(self, mE=None, flex=True, lam=1e-4): self.mE = None if mE is None else torch.tensor(np.asarray(mE, float)); self.flex, self.lam = flex, lam
    def _z(self, G):
        z0 = G @ self.w / self.L
        z = z0 + (self.q * z0 ** 2 + self.k * z0 ** 3 if self.flex else 0)
        if self.mE is not None:
            zE = (G * self.mE) @ self.w / self.L; z = z + self.g * zE * (z0 - zE)
        return z
    def _phi(self, z):
        sp = torch.nn.functional.softplus
        return self.c + sp(self.s) * torch.sigmoid(z + self.a) + sp(self.t) * z
    def fit(self, G, y):
        torch.manual_seed(0)
        with torch.enable_grad():
            G = torch.tensor(np.asarray(G), dtype=torch.float64); self.mu, self.sd = float(np.mean(y)), float(np.std(y) + 1e-9)
            yt = torch.tensor((np.asarray(y) - self.mu) / self.sd); self.L = L = G.shape[1]
            P = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float64))
            self.w = torch.nn.Parameter(torch.full((L,), 4.0, dtype=torch.float64))
            self.a, self.c, self.s, self.t, self.g, self.q, self.k = P(-2.0), P(float(yt.min())), P(1.5), P(-3.0), P(0.0), P(0.0), P(0.0)
            prm = [self.w, self.a, self.c, self.s, self.t] + ([self.q, self.k] if self.flex else []) + ([self.g] if self.mE is not None else [])
            loss = lambda: ((self._phi(self._z(G)) - yt) ** 2).mean() + self.lam * ((self.w - self.w.mean()) ** 2).mean()
            opt = torch.optim.Adam(prm, lr=0.05)
            for _ in range(400):
                opt.zero_grad(); loss().backward(); opt.step()
            opt = torch.optim.LBFGS(prm, lr=1, max_iter=300, history_size=30, line_search_fn="strong_wolfe")
            def cl():
                opt.zero_grad(); l = loss(); l.backward(); return l
            opt.step(cl)
        return self
    def predict(self, G):
        with torch.no_grad(): return self._phi(self._z(torch.tensor(np.asarray(G), dtype=torch.float64))).numpy() * self.sd + self.mu
which = sys.argv[1]
P = load(which); lay = P["layer"]; t = "ref1_harm_D"
y = col(P, t); N = len(y); fold = np.random.default_rng(0).permutation(N) % 5
def cv(make):
    p = np.zeros(N)
    for f in range(5):
        tr = fold != f; p[fold == f] = make().fit(P["G"][tr], y[tr]).predict(P["G"][fold == f])
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
coarse = which == "q15_coarse_mix"
if coarse:
    Ln, V = load("q15_coarse_lines"), load("q15_coarse_val"); yl, yv = col(Ln, t), col(V, t)
    depth = [i for i, s in enumerate(Ln["tags"]) if s.startswith(("lo|", "hi|"))]; des = [i for i, s in enumerate(V["tags"]) if s.startswith(("on|", "off|"))]
    held = [i for i, s in enumerate(V["tags"]) if s.startswith("held")]
rng = np.random.default_rng(7)
cands = [("flex global", lambda: FM(None)), ("flex + early x late c10", lambda: FM((lay <= 10) & (lay >= 0)))] + \
        [(f"flex + random split {k}", (lambda m=rng.random(len(lay)) < 0.4: (lambda: FM(m)))()) for k in range(4)] + [("flex + odd/even", lambda: FM(lay % 2 == 1))]
for name, mk in cands:
    r = cv(mk); s = f"{name:26s} CV R2 {r:.4f}"
    if coarse:
        m = mk().fit(P["G"], y); pl, pv = m.predict(Ln["G"]), m.predict(V["G"])
        s += f" | depth MAE {np.abs(yl-pl)[depth].mean():.3f} designed {np.abs(yv-pv)[des].mean():.3f} held {np.abs(yv-pv)[held].mean():.3f}"
    print(s, flush=True)
