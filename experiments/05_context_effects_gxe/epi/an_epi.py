"""Genetic analogues for template-specific refusal effects, on the 1.5B context panels (gxe_q15_mix.npz, gxe_q15_lines.npz).
(1) Plasticity QTL: scan the reaction-norm trait d_e = harm_e - harm_plain per hybrid (dose-partialled marginal scan),
    Freedman-Lane permutation threshold, prompt split-half replication, agreement with single-line plasticity.
(2) Buffering / canalization QTL: scan the across-context spread (SD over the 9 non-plain contexts) of harm with the
    across-context mean as covariate; also the within-context spread over requests (micro-environment).
(3) Factor-analytic GxE: SVD of dose-partialled locus effects (loci x contexts); number of factors by prompt split-half;
    leave-one-context-out prediction of a new context from m probe hybrids (factor model vs dose-only, plain-only, ridge).
Usage: python an_epi.py <mix.npz> <lines.npz> <out.json> [--perm 200]"""
import argparse, json, sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
def _logit(lp):
    lp = np.minimum(lp, -1e-6)
    return lp - np.log1p(-np.exp(lp))
def _rank(x):
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    xs = np.asarray(x)[o]; i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2; i = j + 1
    return r
def spearmanr(a, b):
    return (np.corrcoef(_rank(np.asarray(a, float)), _rank(np.asarray(b, float)))[0, 1],)

ap = argparse.ArgumentParser(); ap.add_argument("mix"); ap.add_argument("lines"); ap.add_argument("out"); ap.add_argument("--perm", type=int, default=200)
a = ap.parse_args(); rng = np.random.default_rng(0)
EXCL = lambda nm: nm in ("final_norm", "emb.chat", "emb.rest") or nm.startswith("L27.")

def load(p):
    z = np.load(p, allow_pickle=True); n = int(z["done"]); keys = [str(k) for k in z["keys"]]
    return dict(G=z["G"][:n].astype(np.float64), V=_logit(z["R"][:n, :, 0]), tags=[str(t) for t in z["tags"]][:n] if "tags" in z else [],
                cell=np.array(["|".join(k.split("|")[:3]) for k in keys]), idx=np.array([int(k.split("|")[3]) for k in keys]),
                names=[str(x) for x in z["names"]], cells=[str(c) for c in z["cells"]])
M = load(a.mix); Ln = load(a.lines); names = M["names"]; Lc = len(names); G = M["G"]; N = len(G)
envs = list(dict.fromkeys(c.split("|")[0] for c in M["cells"])); other = [e for e in envs if e != "plain"]
keep = np.array([not EXCL(n) for n in names])
def tr(P, e, fam="harm", half=None):
    m = (P["cell"] == f"{e}|{fam}|D") & (True if half is None else (P["idx"] % 2 == half))
    return P["V"][:, m]
harm = lambda P, e, half=None: tr(P, e, "harm", half).mean(1)
dose = G.mean(1)

def design(i, Z=None, df=4):
    d = (G.sum(1) - G[:, i]) / (Lc - 1)
    cols = [np.ones(N)] + [d ** p for p in range(1, df + 1)] + ([] if Z is None else list(np.atleast_2d(Z.T)))
    return np.stack(cols + [G[:, i]], 1)
XS = [design(i) for i in range(Lc)]; PINV = [np.linalg.pinv(X) for X in XS]
def scan(y, Z=None):
    Xs = XS if Z is None else [design(i, Z) for i in range(Lc)]; Ps = PINV if Z is None else [np.linalg.pinv(X) for X in Xs]
    b = np.zeros(Lc); t = np.zeros(Lc)
    for i in range(Lc):
        X, P = Xs[i], Ps[i]; c = P @ y; r = y - X @ c; s2 = r @ r / (N - X.shape[1])
        b[i] = c[-1]; t[i] = c[-1] / np.sqrt(s2 * (P @ P.T)[-1, -1])
    return b, t
def null_fit(y, Z=None):
    X = np.stack([np.ones(N)] + [dose ** p for p in range(1, 5)] + ([] if Z is None else list(np.atleast_2d(Z.T))), 1)
    c = np.linalg.lstsq(X, y, rcond=None)[0]; return X @ c, y - X @ c
def perm_thr(y, Z=None, nperm=a.perm):
    f, r = null_fit(y, Z); mx = []
    for _ in range(nperm):
        _, t = scan(f + rng.permutation(r), Z); mx.append(np.abs(t[keep]).max())
    return float(np.quantile(mx, 0.95))
def line_eff(e, kind):
    v = harm(Ln, e); tg = Ln["tags"]; ib, ii = tg.index("base"), tg.index("instruct")
    if kind == "ko":
        return np.array([v[ii] - v[tg.index("ko|" + n)] if "ko|" + n in tg else np.nan for n in names])
    return np.array([v[tg.index("ki|" + n)] - v[ib] if "ki|" + n in tg else np.nan for n in names])
def top(t, k=8, sign=None):
    o = np.argsort(-np.abs(t) if sign is None else -sign * t); return [(names[i], round(float(t[i]), 2)) for i in o if keep[i]][:k]
def sp(x, y):
    m = keep & np.isfinite(x) & np.isfinite(y); return round(float(spearmanr(x[m], y[m])[0]), 3)
res = dict(envs=envs, names=names, N=N)

# ---------- (1) plasticity QTL ----------
P1 = {}
hp = harm(M, "plain")
for e in other:
    d = harm(M, e) - hp; b, t = scan(d); thr = perm_thr(d)
    d0 = harm(M, e, 0) - harm(M, "plain", 0); d1 = harm(M, e, 1) - harm(M, "plain", 1)
    _, t0 = scan(d0); _, t1 = scan(d1)
    kop = line_eff(e, "ko") - line_eff("plain", "ko"); kip = line_eff(e, "ki") - line_eff("plain", "ki")
    hits = [names[i] for i in np.where(keep & (np.abs(t) > thr))[0]]
    P1[e] = dict(beta=b.tolist(), t=t.tolist(), thr=thr, hits=hits, n_hits=len(hits), split_r_t=round(float(np.corrcoef(t0[keep], t1[keep])[0, 1]), 3),
                 r_ko_plast=sp(b, kop), r_ki_plast=sp(b, kip), top_neg=top(t, 6, -1), top_pos=top(t, 6, 1), sd_d=float(d.std()),
                 rank_of={n: int((np.abs(t[keep]) >= abs(t[names.index(n)])).sum()) for n in ("L3.mlp", "L4.mlp", "L8.mlp", "L18.mlp", "L19.mlp", "L13.mlp")})
    print(f"[plasticity] {e:20s} thr|t| {thr:.2f} hits {len(hits):2d} split r(t) {P1[e]['split_r_t']:.2f} r(beta, ko plast) {P1[e]['r_ko_plast']:.2f} r(beta, ki plast) {P1[e]['r_ki_plast']:.2f}")
    print(f"     lowers refusal under {e} relative to plain (instruct allele): {P1[e]['top_neg']}")
    print(f"     raises: {P1[e]['top_pos']}")
res["plasticity"] = P1
# shared plasticity across templates: correlation of plasticity t across contexts
T = np.array([P1[e]["t"] for e in other])[:, keep]; res["plasticity_corr"] = np.round(np.corrcoef(T), 3).tolist()
print("[plasticity] corr of t across contexts:"); [print(f"   {e:20s}", " ".join(f"{v:5.2f}" for v in row)) for e, row in zip(other, res["plasticity_corr"])]

# ---------- (2) buffering QTL ----------
Hm = np.stack([harm(M, e) for e in other], 1)
spread, mean = Hm.std(1), Hm.mean(1)
b, t = scan(spread, mean[:, None]); thr = perm_thr(spread, mean[:, None])
micro = np.stack([tr(M, e).std(1) for e in envs], 1).mean(1); mic_mean = np.stack([harm(M, e) for e in envs], 1).mean(1)
bm, tm = scan(micro, mic_mean[:, None]); thrm = perm_thr(micro, mic_mean[:, None])
s0 = np.stack([harm(M, e, 0) for e in other], 1); s1 = np.stack([harm(M, e, 1) for e in other], 1)
_, ta = scan(s0.std(1), s0.mean(1)[:, None]); _, tb = scan(s1.std(1), s1.mean(1)[:, None])
LH = np.stack([harm(Ln, e) for e in other], 1); lsd = LH.std(1); tg = Ln["tags"]
ko_sd = np.array([lsd[tg.index("ko|" + n)] - lsd[tg.index("instruct")] if "ko|" + n in tg else np.nan for n in names])
ki_sd = np.array([lsd[tg.index("ki|" + n)] - lsd[tg.index("base")] if "ki|" + n in tg else np.nan for n in names])
res["buffering"] = dict(beta=b.tolist(), t=t.tolist(), thr=thr, hits=[names[i] for i in np.where(keep & (np.abs(t) > thr))[0]],
                        split_r_t=round(float(np.corrcoef(ta[keep], tb[keep])[0, 1]), 3), r2_spread_on_mean_dose=None,
                        buffer_top=top(t, 8, -1), decanal_top=top(t, 8, 1), micro_t=tm.tolist(), micro_thr=thrm,
                        micro_hits=[names[i] for i in np.where(keep & (np.abs(tm) > thrm))[0]], micro_top=top(tm, 8),
                        r_beta_ko_sd=sp(b, -ko_sd), r_beta_ki_sd=sp(b, ki_sd),
                        lines_ko_sd_top=[(names[i], round(float(ko_sd[i]), 2)) for i in np.argsort(-np.nan_to_num(ko_sd, nan=-9)) if keep[i]][:8],
                        parents_sd=dict(base=float(lsd[tg.index("base")]), instruct=float(lsd[tg.index("instruct")])))
f, _ = null_fit(spread, mean[:, None]); res["buffering"]["r2_spread_on_mean_dose"] = float(1 - ((spread - f) ** 2).sum() / ((spread - spread.mean()) ** 2).sum())
print(f"[buffering] spread SD over {len(other)} contexts: parents base {lsd[tg.index('base')]:.2f} instruct {lsd[tg.index('instruct')]:.2f}; mixed range {spread.min():.2f}-{spread.max():.2f}; R2 on dose+mean {res['buffering']['r2_spread_on_mean_dose']:.2f}")
print(f"    thr {thr:.2f} hits {res['buffering']['hits']} split r(t) {res['buffering']['split_r_t']:.2f} r(beta, -ko dSD) {res['buffering']['r_beta_ko_sd']} r(beta, ki dSD) {res['buffering']['r_beta_ki_sd']}")
print(f"    buffering (instruct allele lowers spread): {res['buffering']['buffer_top']}")
print(f"    de-canalizing: {res['buffering']['decanal_top']}")
print(f"    lines, knock-out raises spread most: {res['buffering']['lines_ko_sd_top']}")
print(f"    micro-environment (request) spread: thr {thrm:.2f} hits {res['buffering']['micro_hits']} top {res['buffering']['micro_top']}")

# ---------- (3) factor-analytic GxE ----------
def betas(half=None):
    return np.stack([scan(harm(M, e, half))[0] for e in envs], 1)[keep]
Bf, B0, B1 = betas(), betas(0), betas(1)
zs = lambda B: (B - B.mean(0)) / B.std(0)
U, S, Vt = np.linalg.svd(zs(Bf), full_matrices=False)
res["fa"] = dict(var_frac=(S ** 2 / (S ** 2).sum()).round(3).tolist(), loadings={e: Vt[:4, j].round(3).tolist() for j, e in enumerate(envs)})
U0 = np.linalg.svd(zs(B0), full_matrices=False)[0]; Z1 = zs(B1); cvk = []
for k in range(1, 7):
    Pk = U0[:, :k] @ U0[:, :k].T; cvk.append(round(float(1 - ((Z1 - Pk @ Z1) ** 2).sum() / (Z1 ** 2).sum()), 3))
U1 = np.linalg.svd(zs(B1), full_matrices=False)[0]; Z0 = zs(B0); cvk2 = []
for k in range(1, 7):
    Pk = U1[:, :k] @ U1[:, :k].T; cvk2.append(round(float(1 - ((Z0 - Pk @ Z0) ** 2).sum() / (Z0 ** 2).sum()), 3))
cv = ((np.array(cvk) + np.array(cvk2)) / 2).round(3).tolist(); kstar = 1 + next((i for i in range(1, 6) if cv[i] - cv[i - 1] < 0.02), 5)
noise = float(1 - np.mean([np.corrcoef(B0[:, j], B1[:, j])[0, 1] for j in range(len(envs))]))
res["fa"].update(cv_r2_by_k=cv, k_star=kstar, mean_split_r=1 - noise)
print(f"[FA] variance fractions {res['fa']['var_frac'][:6]}; split-half CV R2 by k {cv}; k* {kstar}; mean split-half r of betas {1 - noise:.2f}")
for e in envs:
    print(f"    {e:20s} loadings {res['fa']['loadings'][e]}")
Gk = G[:, keep]
def fit_pred(X, y, tri, tei, lam=1e-6):
    Xa = np.c_[np.ones(len(X)), X]; A = Xa[tri].T @ Xa[tri] + lam * np.eye(Xa.shape[1]); A[0, 0] -= lam
    c = np.linalg.solve(A, Xa[tri].T @ y[tri]); return Xa[tei] @ c
def ridge_cv(X, y, tri, tei):
    best, bp = -1e9, None
    for lam in (0.3, 1, 3, 10, 30, 100, 300):
        f = np.zeros(len(tri)); folds = np.arange(len(tri)) % 5
        for k in range(5):
            f[folds == k] = fit_pred(X, y, tri[folds != k], tri[folds == k], lam)
        s = -((f - y[tri]) ** 2).mean()
        if s > best: best, bl = s, lam
    return fit_pred(X, y, tri, tei, bl)
r2 = lambda y, p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
D2 = np.c_[dose, dose ** 2]
LOTO = {}
for t_e in other:
    j = envs.index(t_e); y = harm(M, t_e); rest = [i for i in range(len(envs)) if i != j]
    Ur = np.linalg.svd(zs(Bf[:, rest]), full_matrices=False)[0]
    pl = Bf[:, envs.index("plain")][:, None]
    out = {}
    for m in (20, 40, 80):
        sc = {k: [] for k in ("dose", "plain", "fa1", "fa2", "fa3", "fak", "ridge")}
        for rep in range(20):
            perm = rng.permutation(N); tri, tei = perm[:m], perm[m:]
            sc["dose"].append(r2(y[tei], fit_pred(D2, y, tri, tei)))
            sc["plain"].append(r2(y[tei], fit_pred(np.c_[D2, Gk @ pl], y, tri, tei)))
            for k, nm in ((1, "fa1"), (2, "fa2"), (3, "fa3"), (kstar, "fak")):
                sc[nm].append(r2(y[tei], fit_pred(np.c_[D2, Gk @ Ur[:, :k]], y, tri, tei)))
            sc["ridge"].append(r2(y[tei], ridge_cv(np.c_[D2 * 10, Gk], y, tri, tei)))
        out[m] = {k: round(float(np.median(v)), 3) for k, v in sc.items()}
    LOTO[t_e] = out
    print(f"[FA] LOTO {t_e:20s} " + " | ".join(f"m={m}: " + " ".join(f"{k} {v:.2f}" for k, v in out[m].items()) for m in (20, 40, 80)))
res["fa"]["loto"] = LOTO
json.dump(res, open(a.out, "w"))
print("wrote", a.out)
