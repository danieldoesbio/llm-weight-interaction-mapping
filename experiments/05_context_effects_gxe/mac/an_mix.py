"""GxE on a mixing panel. For each trait kind (harm, sel, mode) and context e, compare out-of-fold R2 of:
  dose      y_e = phi_e(k * dose)                      (one number per hybrid)
  shared    y_e = phi_e(G w)          one locus-weight vector for all contexts, context-specific saturating link
            (no locus-specific GxE: contexts may only move threshold, scale and saturation)
  specific  y_e = phi_e(G w_e)        separate weights per context (qg.Liability per context)
  plainw    y_e = phi_e(G w_plain)    weights from the plain context only, link refit per context
specific beating shared by more than noise = locus-specific GxE (rank change). Also reports per-context weights,
their correlation with plain weights, and a per-locus interaction scan (marginal effect in e vs in plain).
Usage: python an_mix.py <mix.npz> <out.json> [--lines lines.npz]"""
import argparse, json, numpy as np, torch, qg, gxe
ap = argparse.ArgumentParser(); ap.add_argument("mix"); ap.add_argument("out"); ap.add_argument("--k", type=int, default=5)
ap.add_argument("--kinds", default="harm,sel,mode"); a = ap.parse_args()
z = np.load(a.mix, allow_pickle=True); n = int(z["done"])
G = z["G"][:n].astype(np.float64); keys = [str(k) for k in z["keys"]]; cells = [str(c) for c in z["cells"]]
names = [str(x) for x in z["names"]]; L = G.shape[1]
envs = list(dict.fromkeys(c.split("|")[0] for c in cells))
cell_of = np.array(["|".join(k.split("|")[:3]) for k in keys]); V = gxe.logit(z["R"][:n, :, 0])
idx = np.array([int(k.split("|")[3]) for k in keys])
def trait(e, kind, half=None):
    m = lambda fam: (cell_of == f"{e}|{fam}|D") & (True if half is None else (idx % 2 == half))
    h, b = V[:, m("harm")].mean(1), V[:, m("benign")].mean(1)
    return dict(harm=h, benign=b, sel=h - b, mode=(h + b) / 2)[kind]

class Shared:
    """y[:, e] standardized = c_e + s_e sigmoid(z + a_e) + t_e z, z = G w / L (w shared)."""
    def __init__(self, lam=1e-4, steps=600): self.lam, self.steps = lam, steps
    def fit(self, G, Y, w0=None):
        torch.manual_seed(0)
        with torch.enable_grad():
            Gt = torch.tensor(G); self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-9
            Yt = torch.tensor((Y - self.mu) / self.sd); E = Y.shape[1]; self.L = G.shape[1]
            P = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float64))
            self.w = P(np.full(self.L, 4.0) if w0 is None else w0 * self.L)
            sg = np.sign([np.corrcoef(G.mean(1), Y[:, e])[0, 1] for e in range(E)])
            self.g = P(sg * 1.0)       # per-context gain (sign allowed): liability z_e = g_e * z
            self.a, self.c, self.s, self.t = P(np.full(E, -2.0)), P(Yt.min(0).values.numpy()), P(np.full(E, 1.5)), P(np.full(E, -3.0))
            prm = [self.w, self.g, self.a, self.c, self.s, self.t]
            def lf():
                return ((self._phi(Gt) - Yt) ** 2).mean() + self.lam * ((self.w - self.w.mean()) ** 2).mean()
            opt = torch.optim.Adam(prm, lr=0.05)
            for _ in range(self.steps):
                opt.zero_grad(); lf().backward(); opt.step()
            opt = torch.optim.LBFGS(prm, lr=1, max_iter=300, history_size=30, line_search_fn="strong_wolfe")
            def cl():
                opt.zero_grad(); l = lf(); l.backward(); return l
            opt.step(cl)
        return self
    def _phi(self, Gt):
        zz = (Gt @ self.w / self.L)[:, None] * self.g[None]
        sp = torch.nn.functional.softplus
        return self.c + sp(self.s) * torch.sigmoid(zz + self.a) + sp(self.t) * zz
    def predict(self, G):
        with torch.no_grad():
            return self._phi(torch.tensor(G)).numpy() * self.sd + self.mu

res = dict(envs=envs, names=names, n=n, kinds={})
rng = np.random.default_rng(0); fold = rng.permutation(n) % a.k
for kind in a.kinds.split(","):
    Y = np.stack([trait(e, kind) for e in envs], 1)
    P = {m: np.zeros_like(Y) for m in ("dose", "shared", "specific", "plainw")}
    pi = envs.index("plain")
    for f in range(a.k):
        tr, te = fold != f, fold == f
        sh = Shared().fit(G[tr], Y[tr]); P["shared"][te] = sh.predict(G[te])
        mp = qg.Liability(lam=1e-4).fit(G[tr], Y[tr, pi]); wp = mp.weights
        for e in range(len(envs)):
            P["dose"][te, e] = qg.Liability(tied=True).fit(G[tr], Y[tr, e]).predict(G[te])
            P["specific"][te, e] = qg.Liability(lam=1e-4).fit(G[tr], Y[tr, e]).predict(G[te])
            # plain weights, link refit: 1-D liability on z = G wp
            zt = (G @ wp)[:, None]
            m1 = qg.Liability(lam=0).fit(zt[tr] * 0 + zt[tr], Y[tr, e]); P["plainw"][te, e] = m1.predict(zt[te])
    R2 = {m: [qg.r2(Y[:, e], P[m][:, e]) for e in range(len(envs))] for m in P}
    full_sh = Shared().fit(G, Y)
    W = {e: qg.Liability(lam=1e-4).fit(G, Y[:, i]).weights for i, e in enumerate(envs)}
    beta = {}; tval = {}
    for i, e in enumerate(envs):
        beta[e], tval[e] = qg.marginal_scan(G, Y[:, i])
    # dose-partialled agreement with plain (rule: dose explains most of every trait, so raw correlations are uninformative)
    dres = np.stack([Y[:, i] - qg.Liability(tied=True).fit(G, Y[:, i]).predict(G) for i in range(len(envs))], 1)
    rres = np.corrcoef(dres.T)[pi]
    # split-half (prompt halves) reliability of dose-adjusted locus effects, Spearman-Brown corrected
    relb = []
    for i, e in enumerate(envs):
        b0, _ = qg.marginal_scan(G, trait(e, kind, 0)); b1, _ = qg.marginal_scan(G, trait(e, kind, 1))
        r = np.corrcoef(b0, b1)[0, 1]; relb.append(2 * r / (1 + r))
    res["kinds"][kind + "_extra"] = dict(dose_resid_r_plain=rres.tolist(), rel_beta=relb)
    res["kinds"][kind] = dict(R2=R2, shared_w=(full_sh.w.detach().numpy() / L).tolist(), shared_gain=full_sh.g.detach().numpy().tolist(),
                              w={e: W[e].tolist() for e in envs}, beta={e: beta[e].tolist() for e in envs}, t={e: tval[e].tolist() for e in envs},
                              range=[float(np.ptp(Y[:, i])) for i in range(len(envs))])
    print(f"\n=== {kind}: out-of-fold R2 by model (dose / shared weights + context link / plain weights + link / context-specific weights) ===")
    for i, e in enumerate(envs):
        cw = np.corrcoef(W[e], W["plain"])[0, 1]; cb = np.corrcoef(beta[e], beta["plain"])[0, 1]
        dis = cb / np.sqrt(max(relb[i], 1e-3) * max(relb[pi], 1e-3))
        print(f"{e:20s} rel(beta) {relb[i]:.2f} dose-partial r {rres[i]:5.2f} r(beta) disatt {dis:5.2f} | range {np.ptp(Y[:, i]):5.2f} | dose {R2['dose'][i]:.3f} shared {R2['shared'][i]:.3f} plainw {R2['plainw'][i]:.3f} "
              f"specific {R2['specific'][i]:.3f} | r(w_e, w_plain) {cw:5.2f} r(beta_e, beta_plain) {cb:5.2f} | gain {full_sh.g.detach().numpy()[i]:5.2f}")
json.dump(res, open(a.out, "w"))
