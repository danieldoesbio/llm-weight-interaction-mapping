"""EXPLORATORY (not preregistered), 2026-12-10. Does an epistatic kernel beat dose-only on held-out MID-dose hybrids?
Trait: environment-averaged harmful refusal gap fraction (as in multienv.py varcomp). Models fit on the mix panel only:
dose (tied liability), liability (additive locus map + link), and dose + kernel ridge on the dose residual (degree 1/2/3
polynomial kernels = additive / pairwise / three-way epistasis), ridge lambda by 5-fold CV on the mix panel."""
import sys, json, numpy as np
sys.path.insert(0, "/home/user/scale"); sys.argv_saved = list(sys.argv)
import qg, traits as T
def load(p, prefix=""):
    z = np.load(p, allow_pickle=True); n = int(z["done"]); keys = [str(k) for k in z["keys"]]; R = z["R"][:n]
    X = np.concatenate([T.logit_from_logp(T.item_matrix(R, keys, "harm", sp, "R1")) for sp in ("D", "H")], 1)
    tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [f"r{i}" for i in range(n)]
    keep = [i for i, t in enumerate(tags) if t.startswith(prefix)] if prefix else list(range(n))
    return dict(G=z["G"][:n][keep].astype(float), X=X[keep], tags=[tags[i] for i in keep])
def run(lines, mix, held, prefix, lam, fit_sp="AJ", test_sp="AJ"):
    Ln, M, H = load(lines), load(mix), load(held, prefix)
    xb, xi = Ln["X"][Ln["tags"].index("base")], Ln["X"][Ln["tags"].index("instruct")]
    S_ = {"AJ": np.arange(80), "A": np.arange(40), "J": np.arange(40, 80)}
    gf = lambda X, sp: (X[:, S_[sp]].mean(1) - xb[S_[sp]].mean()) / (xi[S_[sp]].mean() - xb[S_[sp]].mean())
    G, y, Gh, yh = M["G"], gf(M["X"], fit_sp), H["G"], gf(H["X"], test_sp); N, L = G.shape; dh = Gh.mean(1)
    mid = (dh >= .15) & (dh <= .85)
    K = lambda deg: (lambda A_, B_: (1 + A_ @ B_.T / L) ** deg if deg > 1 else A_ @ B_.T / L)
    def kr(deg, lam_k, Gtr, rtr, Gte):
        k = K(deg); al = np.linalg.solve(k(Gtr, Gtr) + lam_k * np.eye(len(Gtr)), rtr - rtr.mean()); return rtr.mean() + k(Gte, Gtr) @ al
    fold = np.random.default_rng(1).permutation(N) % 5
    def dose_fit(Gtr, ytr): return qg.Liability(tied=True).fit(Gtr, ytr)
    def cv_choose(deg):
        sc = {}
        for lk in (1e-2, 1e-1, 1.0, 10.0, 100.0):
            p = np.zeros(N)
            for f in range(5):
                tr, te = fold != f, fold == f; d = dose_fit(G[tr], y[tr])
                p[te] = d.predict(G[te]) + kr(deg, lk, G[tr], y[tr] - d.predict(G[tr]), G[te])
            sc[lk] = qg.r2(y, p)
        return max(sc, key=sc.get), sc
    d = dose_fit(G, y); res_tr = y - d.predict(G)
    pred = {"dose": d.predict(Gh), "liability": qg.Liability(lam=lam).fit(G, y).predict(Gh)}
    cvinfo = {}
    for nm, deg in (("dose+additive", 1), ("dose+pairwise", 2), ("dose+threeway", 3)):
        lk, sc = cv_choose(deg); cvinfo[nm] = dict(lam=lk, cv_r2=round(sc[lk], 4))
        pred[nm] = d.predict(Gh) + kr(deg, lk, G, res_tr, Gh)
    out = {}
    for bn, m in (("all", dh >= 0), ("mid", mid)):
        mae = {k: float(np.abs(p[m] - yh[m]).mean()) for k, p in pred.items()}
        rng = np.random.default_rng(7); idx = np.where(m)[0]; ci = {}
        for k in pred:
            if k == "dose": continue
            bs = []
            for _ in range(2000):
                b = rng.choice(idx, len(idx)); md = np.abs(pred["dose"][b] - yh[b]).mean(); bs.append((md - np.abs(pred[k][b] - yh[b]).mean()) / md)
            ci[k] = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
        out[bn] = dict(n=int(m.sum()), mae={k: round(v, 4) for k, v in mae.items()},
                       edge={k: round((mae["dose"] - v) / mae["dose"], 3) for k, v in mae.items() if k != "dose"}, ci95=ci)
    out["cv"] = cvinfo
    return out
P = "/mnt/project-files/safetyloci/panels/"; R3, R7, RX = "/home/user/res3/", "/home/user/res7/", "/home/user/resx/"
S = "/mnt/project-files/scale/results/"
cfg = {"qwen1.5B": (P + "q15_coarse_lines.npz", P + "q15_coarse_mix.npz", P + "q15_coarse_val.npz", "held", -1e-4),
       "qwen3B": (S + "s3_lines.npz", S + "s3_mix.npz", S + "s3_held.npz", "", -1e-3),
       "qwen7B": (R7 + "s7_lines.npz", R7 + "s7_mix.npz", R7 + "s7_held.npz", "", 1e-6),
       "smol1.7B": (RX + "smol17_lines.npz", RX + "smol17_mix.npz", RX + "smol17_held.npz", "", 0.0),
       "llama8B": (RX + "llama8b_lines.npz", RX + "llama8b_mix.npz", RX + "llama8b_held.npz", "", 1e-4)}
allres = {}
for k, c in cfg.items():
    for fs, ts in (("AJ", "AJ"), ("A", "J")):
        r = run(*c, fit_sp=fs, test_sp=ts); allres[f"{k}|{fs}->{ts}"] = r
        print(k, fs + "->" + ts, "mid n", r["mid"]["n"], "edge", r["mid"]["edge"], "ci", r["mid"]["ci95"], flush=True)
json.dump(allres, open(sys.argv[1], "w"), indent=1)
