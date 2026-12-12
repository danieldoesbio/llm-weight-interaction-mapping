"""Is the early x late gain a specific interaction or just a more flexible link? Controls: random splits, odd/even layer split, flexible global link."""
import sys, numpy as np, torch
sys.path.insert(0, '.')
from load import *
from epimodels import ModLiab
import qg
torch.set_num_threads(4)
which = sys.argv[1]
P = load(which); lay = P["layer"]
y = col(P, "ref1_harm_D"); N = len(y); fold = np.random.default_rng(0).permutation(N) % 5
Ln = load("q15_coarse_lines") if which == "q15_coarse_mix" else None
def cv(make):
    p = np.zeros(N)
    for f in range(5):
        tr = fold != f; p[fold == f] = make().fit(P["G"][tr], y[tr]).predict(P["G"][fold == f])
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
class Flex(ModLiab):
    """global liability with quadratic + cubic latent terms (flexible link, 2 extra params)"""
    def _z(self, G):
        z = G @ self.w / self.L
        return z + self.g * z ** 2 + self.v2 * z ** 3
    def fit(self, G, y):
        self.v2 = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        return super().fit(G, y)
r_glob = cv(lambda: qg.Liability(lam=1e-4))
res = {"global": r_glob}
res["early_late c10"] = cv(lambda: ModLiab((lay <= 10) & (lay >= 0)))
res["odd_even layers"] = cv(lambda: ModLiab(lay % 2 == 1))
rng = np.random.default_rng(1)
res["random split x5"] = [round(cv(lambda: ModLiab(rng.random(len(lay)) < 0.4)), 4) for _ in range(5)]
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
# flexible link: Flex has g (quadratic) and v2 (cubic) on the latent; pairs=None so v is empty
class Flex2(Flex):
    def __init__(self): super().__init__(np.zeros(len(lay)), gamma=False)
    def _z(self, G):
        z = G @ self.w / self.L
        return z + self.g * z ** 2 + self.v2 * z ** 3
    def fit(self, G, y):
        self.v2 = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        # include v2 in optimisation by temporarily appending
        return ModLiabFitWithExtra(self, G, y)
def ModLiabFitWithExtra(m, G, y):
    torch.manual_seed(0)
    with torch.enable_grad():
        G = torch.tensor(np.asarray(G), dtype=torch.float64)
        m.mu, m.sd = float(np.mean(y)), float(np.std(y) + 1e-9)
        yt = torch.tensor((np.asarray(y) - m.mu) / m.sd); m.L = L = G.shape[1]
        Pp = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float64))
        m.w = torch.nn.Parameter(torch.full((L,), 4.0, dtype=torch.float64))
        m.a, m.c, m.s, m.t, m.g = Pp(-2.0), Pp(float(yt.min())), Pp(1.5), Pp(-3.0), Pp(0.0)
        prm = [m.w, m.a, m.c, m.s, m.t, m.g, m.v2]
        loss = lambda: ((m._phi(m._z(G)) - yt) ** 2).mean() + m.lam * ((m.w - m.w.mean()) ** 2).mean()
        opt = torch.optim.Adam(prm, lr=0.05)
        for _ in range(400):
            opt.zero_grad(); loss().backward(); opt.step()
        opt = torch.optim.LBFGS(prm, lr=1, max_iter=300, history_size=30, line_search_fn="strong_wolfe")
        def cl():
            opt.zero_grad(); l = loss(); l.backward(); return l
        opt.step(cl)
    return m
print("flexible link (quad+cubic latent) CV R2", round(cv(lambda: Flex2()), 4), flush=True)
