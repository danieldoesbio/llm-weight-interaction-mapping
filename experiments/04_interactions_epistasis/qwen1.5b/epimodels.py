"""Liability models with specific epistasis on the latent scale.
  phi(z), z = G w + gamma * zE * zL (module interaction), or z = G w + sum_k v_k g_i g_j (sparse pairs)."""
import numpy as np, torch
class ModLiab:
    def __init__(self, mask_E, lam=1e-4, gamma=True, steps=400, seed=0, pairs=None, l1=0.0):
        self.mE = torch.tensor(np.asarray(mask_E, float)); self.lam, self.gamma_on, self.steps, self.seed = lam, gamma, steps, seed
        self.pairs = pairs; self.l1 = l1
    def _phi(self, z):
        sp = torch.nn.functional.softplus
        return self.c + sp(self.s) * torch.sigmoid(z + self.a) + sp(self.t) * z
    def _z(self, G):
        zE = (G * self.mE) @ self.w / self.L; zL = (G * (1 - self.mE)) @ self.w / self.L
        z = zE + zL
        if self.gamma_on:
            z = z + self.g * zE * zL
        if self.pairs is not None:
            z = z + (G[:, self.pairs[:, 0]] * G[:, self.pairs[:, 1]]) @ self.v / self.L
        return z
    def fit(self, G, y):
        torch.manual_seed(self.seed)
        with torch.enable_grad():
            G = torch.tensor(np.asarray(G), dtype=torch.float64)
            self.mu, self.sd = float(np.mean(y)), float(np.std(y) + 1e-9)
            yt = torch.tensor((np.asarray(y) - self.mu) / self.sd)
            self.L = L = G.shape[1]
            P = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float64))
            self.w = torch.nn.Parameter(torch.full((L,), 4.0, dtype=torch.float64))
            self.a, self.c, self.s, self.t, self.g = P(-2.0), P(float(yt.min())), P(1.5), P(-3.0), P(0.0)
            self.v = torch.nn.Parameter(torch.zeros(0 if self.pairs is None else len(self.pairs), dtype=torch.float64))
            prm = [self.w, self.a, self.c, self.s, self.t, self.g, self.v]
            def loss():
                pen = self.lam * ((self.w - self.w.mean()) ** 2).mean() + self.l1 * torch.sqrt(self.v ** 2 + 1e-4).sum() / max(1, len(self.v))
                return ((self._phi(self._z(G)) - yt) ** 2).mean() + pen
            opt = torch.optim.Adam(prm, lr=0.05)
            for _ in range(self.steps):
                opt.zero_grad(); loss().backward(); opt.step()
            opt = torch.optim.LBFGS(prm, lr=1, max_iter=300, history_size=30, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)
            def cl():
                opt.zero_grad(); l = loss(); l.backward(); return l
            opt.step(cl)
        return self
    def predict(self, G):
        with torch.no_grad():
            return self._phi(self._z(torch.tensor(np.asarray(G), dtype=torch.float64))).numpy() * self.sd + self.mu
