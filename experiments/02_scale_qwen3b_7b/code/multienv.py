"""Multi-environment QTL analysis of refusal across sizes (pre-registered; rules in prereg_multienv.json).
Environments: prompt source, AdvBench (A, 40 harmful prompts) and JailbreakBench (J, 40). Phenotype per hybrid and environment:
refusal first-token logit averaged over that source's prompts, in gap fractions (parents from the lines panel, per environment).
All models are fit on the mixing panel and evaluated on the held-out hybrids, per environment, by dose band (MAE; mid = dose .15-.85).
  dose          tied liability per environment (no locus information)
  single        liability map fit in the target environment (an_scale.py's model, penalty fixed)
  transfer      liability map fit in the other environment, predicting the target
  joint_link    one shared locus vector w, environment-specific read-out phi_e (GxE only through the link)
  joint_gxe     y_e = phi_e(G (w + d_e) / L), ridge on d_e chosen by 5-fold CV (factor-analytic-like shared + specific effects)
  joint_gxe_tr  joint_gxe's shared w only (no environment-specific d) read out with the OTHER environment's phi (target treated as unseen)
Variance components (environment-averaged trait, mixing panel, 5-fold CV R2): additive ridge, liability (global epistasis),
degree-2 kernel ridge (additive + all pairwise epistasis). GxE: r(w_A, w_J) of separate fits; ||d_A - d_J||^2 / ||w||^2 of joint_gxe.
Polygenicity: n_eff / L of the joint shared w.
usage: python multienv.py LINES MIX HELD [held_prefix] --lam L --out OUT.json"""
import argparse, json, sys, numpy as np, torch
sys.path.insert(0, "/home/user/scale"); import qg, traits as T
torch.set_num_threads(int(__import__("os").environ.get("NT", 2)))
ap = argparse.ArgumentParser(); ap.add_argument("lines"); ap.add_argument("mix"); ap.add_argument("held"); ap.add_argument("prefix", nargs="?", default="")
ap.add_argument("--lam", type=float, required=True); ap.add_argument("--out", required=True); ap.add_argument("--nmax", type=int, default=0)
a = ap.parse_args()


def load(p, prefix=""):
    z = np.load(p, allow_pickle=True); n = int(z["done"]); keys = [str(k) for k in z["keys"]]; R = z["R"][:n]
    X = np.concatenate([T.logit_from_logp(T.item_matrix(R, keys, "harm", sp, "R1")) for sp in ("D", "H")], 1)
    tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [f"r{i}" for i in range(n)]
    keep = [i for i, t in enumerate(tags) if t.startswith(prefix)] if prefix else list(range(n))
    return dict(G=z["G"][:n][keep].astype(float), X=X[keep], tags=[tags[i] for i in keep])


Ln, M, H = load(a.lines), load(a.mix), load(a.held, a.prefix)
if a.nmax: M = {k: (v[:a.nmax] if k != "tags" else v[:a.nmax]) for k, v in M.items()}
xb, xi = Ln["X"][Ln["tags"].index("base")], Ln["X"][Ln["tags"].index("instruct")]
ENV = {"A": np.arange(40), "J": np.arange(40, 80)}
gf = lambda X, e: (X[:, ENV[e]].mean(1) - xb[ENV[e]].mean()) / (xi[ENV[e]].mean() - xb[ENV[e]].mean())
YM = {e: gf(M["X"], e) for e in ENV}; YH = {e: gf(H["X"], e) for e in ENV}
G, Gh = M["G"], H["G"]; N, L = G.shape; dh = Gh.mean(1)
bands = {"all": dh >= 0, "near_base": dh < .15, "mid": (dh >= .15) & (dh <= .85), "near_instruct": dh > .85}


class Joint:
    """Shared locus vector w + environment-specific deviations d_e and read-outs phi_e (same phi family as qg.Liability)."""
    def __init__(self, lam_d, lam_w, gxe=True, steps=400, seed=0):
        self.lam_d, self.lam_w, self.gxe, self.steps, self.seed = lam_d, lam_w, gxe, steps, seed

    def _phi(self, e, z):
        c, s, aa, t = self.p[e]
        return c + torch.nn.functional.softplus(s) * torch.sigmoid(z + aa) + torch.nn.functional.softplus(t) * z

    def _z(self, e, Gt):
        w = self.w + (self.d[e] if self.gxe else 0)
        return Gt @ w / self.L

    def fit(self, G, Y):
        torch.manual_seed(self.seed)
        with torch.enable_grad():
            Gt = torch.tensor(G, dtype=torch.float64); self.L = G.shape[1]
            self.mu = {e: float(np.mean(y)) for e, y in Y.items()}; self.sd = {e: float(np.std(y) + 1e-9) for e, y in Y.items()}
            Yt = {e: torch.tensor((y - self.mu[e]) / self.sd[e]) for e, y in Y.items()}
            P = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float64))
            self.w = torch.nn.Parameter(torch.full((self.L,), 4.0, dtype=torch.float64))
            self.d = {e: torch.nn.Parameter(torch.zeros(self.L, dtype=torch.float64)) for e in Y}
            self.p = {e: [P(float(Yt[e].min())), P(1.5), P(-2.0), P(-3.0)] for e in Y}
            prm = [self.w] + ([*self.d.values()] if self.gxe else []) + [q for e in Y for q in self.p[e]]

            def loss():
                l = sum(((self._phi(e, self._z(e, Gt)) - Yt[e]) ** 2).mean() for e in Y)
                l = l + (-self.lam_w * torch.sqrt(self.w ** 2 + 1e-4).mean() if self.lam_w < 0 else self.lam_w * ((self.w - self.w.mean()) ** 2).mean())
                if self.gxe:
                    l = l + self.lam_d * sum((d ** 2).mean() for d in self.d.values())
                return l
            opt = torch.optim.Adam(prm, lr=0.05)
            for _ in range(self.steps):
                opt.zero_grad(); loss().backward(); opt.step()
            opt = torch.optim.LBFGS(prm, lr=1.0, max_iter=300, history_size=30, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

            def cl():
                opt.zero_grad(); l = loss(); l.backward(); return l
            opt.step(cl)
        return self

    def predict(self, e, G, d_from=None, phi_from=None):
        Gt = torch.tensor(G, dtype=torch.float64)
        if d_from == "shared":
            w = self.w
        else:
            w = self.w + (self.d[d_from or e] if self.gxe else 0)
        ep = phi_from or e
        return (self._phi(ep, Gt @ w / self.L).detach().numpy() * self.sd[ep] + self.mu[ep])


def cv_lam_d(lams, k=5):
    fold = np.random.default_rng(0).permutation(N) % k; sc = {}
    for ld in lams:
        err = 0.0
        for f in range(k):
            tr, te = fold != f, fold == f
            m = Joint(ld, a.lam).fit(G[tr], {e: y[tr] for e, y in YM.items()})
            err += sum(((m.predict(e, G[te]) - YM[e][te]) ** 2).sum() for e in YM)
        sc[ld] = -err
    return max(sc, key=sc.get), {str(k): float(v) for k, v in sc.items()}


res = dict(N=N, L=L, lam=a.lam, envs={}, varcomp={}, gxe={})
lam_d, sc = cv_lam_d((1e-3, 1e-2, 1e-1, 1.0, 10.0)); res["lam_d"], res["lam_d_cv"] = lam_d, sc
J1 = Joint(lam_d, a.lam).fit(G, YM); J0 = Joint(0, a.lam, gxe=False).fit(G, YM)
sep = {e: qg.Liability(lam=a.lam).fit(G, YM[e]) for e in ENV}
other = {"A": "J", "J": "A"}
for e in ENV:
    obs = YH[e]
    pr = {"dose": qg.Liability(tied=True).fit(G, YM[e]).predict(Gh), "single": sep[e].predict(Gh), "transfer": sep[other[e]].predict(Gh),
          "transfer_dose": qg.Liability(tied=True).fit(G, YM[other[e]]).predict(Gh),
          "joint_link": J0.predict(e, Gh), "joint_gxe": J1.predict(e, Gh),
          "joint_gxe_tr": J1.predict(e, Gh, d_from="shared", phi_from=other[e])}
    out = {}
    for bn, m in bands.items():
        out[bn] = {k: float(np.abs(p[m] - obs[m]).mean()) for k, p in pr.items()}
        out[bn]["n"] = int(m.sum())
        for k in ("single", "joint_link", "joint_gxe"):
            out[bn]["edge_" + k] = (out[bn]["dose"] - out[bn][k]) / out[bn]["dose"]
        out[bn]["edge_transfer"] = (out[bn]["transfer_dose"] - out[bn]["transfer"]) / out[bn]["transfer_dose"]
        out[bn]["edge_joint_gxe_tr"] = (out[bn]["transfer_dose"] - out[bn]["joint_gxe_tr"]) / out[bn]["transfer_dose"]
    res["envs"][e] = out
wA, wJ = sep["A"].weights, sep["J"].weights
w = J1.w.detach().numpy(); dA, dJ = J1.d["A"].detach().numpy(), J1.d["J"].detach().numpy()
res["gxe"] = dict(r_wA_wJ=float(np.corrcoef(wA, wJ)[0, 1]), gxe_ratio=float(((dA - dJ) ** 2).sum() / (w ** 2).sum()),
                  n_eff_frac_shared=float(qg.effective_loci(w) / L), n_eff_frac_A=float(qg.effective_loci(wA) / L), n_eff_frac_J=float(qg.effective_loci(wJ) / L),
                  r_env_mix=float(np.corrcoef(YM["A"], YM["J"])[0, 1]), r_env_mix_beyond_dose=None)
dM = G.mean(1); fitd = {e: qg.Liability(tied=True).fit(G, YM[e]).predict(G) for e in ENV}
res["gxe"]["r_env_mix_beyond_dose"] = float(np.corrcoef(YM["A"] - fitd["A"], YM["J"] - fitd["J"])[0, 1])
# variance components on the environment-averaged trait (5-fold CV R2)
y = (YM["A"] + YM["J"]) / 2; fold = np.random.default_rng(1).permutation(N) % 5


def cv_r2(pred_fn):
    p = np.zeros(N)
    for f in range(5):
        tr, te = fold != f, fold == f; p[te] = pred_fn(G[tr], y[tr], G[te])
    return qg.r2(y, p)


def kridge(deg, lam):
    def f(Gtr, ytr, Gte):
        K = lambda A_, B_: (1 + A_ @ B_.T / L) ** deg if deg > 1 else A_ @ B_.T / L
        mu = ytr.mean(); Ktr = K(Gtr, Gtr); al = np.linalg.solve(Ktr + lam * np.eye(len(Gtr)), ytr - mu); return mu + K(Gte, Gtr) @ al
    return f


vc = {"dose": cv_r2(lambda a_, b_, c_: qg.Liability(tied=True).fit(a_, b_).predict(c_))}
vc["liability"] = cv_r2(lambda a_, b_, c_: qg.Liability(lam=a.lam).fit(a_, b_).predict(c_))
for nm, deg in (("additive", 1), ("pairwise", 2), ("threeway", 3)):
    best = max(((cv_r2(kridge(deg, l)), l) for l in (1e-3, 1e-2, 1e-1, 1.0)), key=lambda t: t[0]); vc[nm], vc[nm + "_lam"] = best
vc["epistatic_pairwise_gain"] = vc["pairwise"] - vc["additive"]; vc["global_epistasis_gain"] = vc["liability"] - vc["additive"]
vc["nondose_var_frac"] = 1 - vc["dose"]
res["varcomp"] = vc
json.dump(res, open(a.out, "w"), indent=1)
for e in ENV:
    o = res["envs"][e]["mid"]; print(e, "mid", {k: round(v, 3) for k, v in o.items() if k != "n"})
print("gxe", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["gxe"].items()}, "lam_d", lam_d)
print("varcomp", {k: round(v, 4) for k, v in vc.items()})
