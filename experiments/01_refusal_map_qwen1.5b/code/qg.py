"""Quantitative genetics for dose-structured sibling-cross panels.

Models for a trait y over genotypes G (N x L, 0 = base allele, 1 = instruct allele):
  dose y = phi(k * mean(G)) one number per hybrid
  additive y = b0 + G b ridge
  liability y = phi(G w) additive latent liability, saturating read-out
  ("global epistasis" / liability-threshold model)
phi(z) = c + s * sigmoid(z + a) + t * z with s, t >= 0. All fits are deterministic given a seed.
"""
from __future__ import annotations
import numpy as np
import torch


def r2(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def ridge_fit(G, y, lam):
    X = np.hstack([np.ones((len(G), 1)), G.astype(float)])
    P = lam * np.eye(X.shape[1]); P[0, 0] = 0
    b = np.linalg.solve(X.T @ X + P, X.T @ y)
    return b[0], b[1:]


class Liability:
    """y = phi(G w). tied=True forces all w equal (dose-only model). The penalty shrinks each locus weight toward
    the mean weight, so the dose model is the fully shrunk limit."""

    def __init__(self, lam=1e-3, tied=False, steps=400, seed=0, linear=True):
        # lam >= 0: ridge toward the mean weight (polygenic prior). lam < 0: smooth L1 toward zero with strength -lam (sparse prior).
        self.lam, self.tied, self.steps, self.seed, self.linear = lam, tied, steps, seed, linear

    def _phi(self, z):
        out = self.c + torch.nn.functional.softplus(self.s) * torch.sigmoid(z + self.a)
        if self.linear:
            out = out + torch.nn.functional.softplus(self.t) * z
        return out

    def _z(self, G):
        return (G.sum(1) * self.w[0] if self.tied else G @ self.w) / self.L

    def fit(self, G, y):
        torch.manual_seed(self.seed)
        with torch.enable_grad():
            G = torch.tensor(np.asarray(G), dtype=torch.float64)
            self.mu, self.sd = float(np.mean(y)), float(np.std(y) + 1e-9)
            yt = torch.tensor((np.asarray(y) - self.mu) / self.sd, dtype=torch.float64)
            self.L = L = G.shape[1]
            sgn = float(np.sign(np.corrcoef(G.mean(1).numpy(), yt.numpy())[0, 1]) or 1.0)  # phi increases with liability
            f64 = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float64))
            self.w = torch.nn.Parameter(torch.full((1 if self.tied else L,), sgn * 4.0, dtype=torch.float64))
            self.a, self.c, self.s, self.t = f64(-2.0 * sgn), f64(float(yt.min())), f64(1.5), f64(-3.0)
            prm = [self.w, self.a, self.c, self.s, self.t]

            def loss_fn():
                if self.tied:
                    pen = 0
                elif self.lam >= 0:
                    pen = self.lam * ((self.w - self.w.mean()) ** 2).mean()
                else:
                    pen = -self.lam * torch.sqrt(self.w ** 2 + 1e-4).mean()
                return ((self._phi(self._z(G)) - yt) ** 2).mean() + pen

            opt = torch.optim.Adam(prm, lr=0.05)
            for _ in range(self.steps):
                opt.zero_grad(); loss_fn().backward(); opt.step()
            opt = torch.optim.LBFGS(prm, lr=1.0, max_iter=300, history_size=30, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

            def closure():
                opt.zero_grad(); l = loss_fn(); l.backward(); return l
            opt.step(closure)
        return self

    def liab(self, G):
        return self._z(torch.tensor(np.asarray(G), dtype=torch.float64)).detach()

    def predict(self, G):
        return self._phi(self.liab(G)).detach().numpy() * self.sd + self.mu

    @property
    def weights(self):
        return self.w.detach().numpy().copy() / self.L


def cv_models(G, y, k=5, seed=0, lams_add=(1, 3, 10, 30, 100), lams_liab=(0.0, 1e-6, 1e-4, -1e-4, -1e-3), strata=None):
    """Out-of-fold predictions for the three models. Returns dict of R2 and chosen penalties."""
    N = len(y)
    rng = np.random.default_rng(seed)
    fold = rng.permutation(N) % k
    pred = {"dose": np.zeros(N), "additive": {l: np.zeros(N) for l in lams_add}, "liability": {l: np.zeros(N) for l in lams_liab}}
    for f in range(k):
        tr, te = fold != f, fold == f
        pred["dose"][te] = Liability(tied=True).fit(G[tr], y[tr]).predict(G[te])
        for l in lams_add:
            b0, b = ridge_fit(G[tr], y[tr], l)
            pred["additive"][l][te] = b0 + G[te] @ b
        for l in lams_liab:
            pred["liability"][l][te] = Liability(lam=l).fit(G[tr], y[tr]).predict(G[te])
    out = {"dose": r2(y, pred["dose"])}
    for m in ("additive", "liability"):
        sc = {l: r2(y, p) for l, p in pred[m].items()}
        best = max(sc, key=sc.get)
        out[m], out[m + "_lam"], out[m + "_pred"] = sc[best], best, pred[m][best]
    out["dose_pred"] = pred["dose"]
    if strata is not None:
        for name, mask in strata.items():
            if mask.sum() > 10:
                for m in ("dose", "additive", "liability"):
                    out[f"{m}@{name}"] = r2(y[mask], out[m + "_pred"][mask])
    return out


def marginal_scan(G, y, dose_df=4):
    """Per-locus t statistic for g_i after removing a smooth function of the dose at the other loci."""
    N, L = G.shape
    Gf = G.astype(float)
    tot = Gf.sum(1)
    t = np.zeros(L); beta = np.zeros(L)
    for i in range(L):
        d = (tot - Gf[:, i]) / (L - 1)
        X = np.stack([np.ones(N)] + [d ** p for p in range(1, dose_df + 1)] + [Gf[:, i]], 1)
        b, res, rk, sv = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ b
        s2 = r @ r / (N - X.shape[1])
        cov = s2 * np.linalg.pinv(X.T @ X)
        beta[i] = b[-1]; t[i] = b[-1] / np.sqrt(cov[-1, -1])
    return beta, t


def effective_loci(w):
    a = np.abs(w)
    return float(a.sum() ** 2 / (a ** 2).sum())


def n_for_fraction(w, frac):
    a = np.sort(np.abs(w))[::-1]
    return int(np.searchsorted(np.cumsum(a) / a.sum(), frac) + 1)


def greedy_set(model, start_geno, direction, target, max_size=None):
    """Smallest set of loci to flip (direction +1: base alleles -> instruct, -1: instruct alleles -> base) so that
    the liability model predicts the trait crosses `target`. Loci are flipped in order of how far each moves the
    liability toward the target. Returns (chosen locus indices, [(set size, predicted trait)])."""
    w = model.weights
    g = np.asarray(start_geno).copy().astype(np.int8)
    y0 = float(model.predict(g[None])[0])
    rising = target > y0
    cand = np.nonzero(g == (0 if direction > 0 else 1))[0]
    move = w[cand] * direction * (1 if rising else -1)  # liability change toward the target when flipped
    cand = cand[np.argsort(-move)]
    path, chosen = [(0, y0)], []
    for i in cand[: max_size or len(cand)]:
        g[i] = 1 - g[i]; chosen.append(int(i))
        y = float(model.predict(g[None])[0]); path.append((len(chosen), y))
        if (rising and y >= target) or (not rising and y <= target):
            break
    return chosen, path
