"""Backcross panel analysis (PREREG_bc.md). python bc_an.py -> runs/bc_result.json
Per side (KO: B donors in all-I; KI: I donors in all-B), x_gj = 1 if candidate j is a donor in genotype g.
y = refusal rate over the 48 mapping prompts (mean of per-prompt shares) and lg = log((k+.5)/(n-k+.5)) on pooled counts.
Mains: OLS y ~ 1 + x (32 candidates): effect of adding donor j in the destination background.
Pairs: all 496; each pair by OLS y ~ 1 + x + x_i x_j, t test of the pair coefficient, BH FDR .1 and Bonferroni .05.
Reliability: odd/even prompt halves, r of mains and of pair coefficients; sign agreement of FDR pairs.
Gate pairs: share of FDR pairs that join an early (L0-10) and a late (L11-27) locus, and mean early x late pair coefficient vs the rest.
Background dependence: Spearman between the oriented backcross mains and the RG (50/50) panel mains on the same candidates.
Cross sets, k in {6, 12, 24}, chosen within the side's candidates:
  cross_BC      greedy forward + best-swap on the lg-scale joint model (mains + FDR pairs, refit) (PRIMARY)
  cross_BC_add  top-k lg mains (additive, same panel)
KO picks donors that lower refusal most; KI picks donors that raise it most."""
import os, json, numpy as np
from math import erf, sqrt
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("RF_ROOT", os.path.join(HERE, ".."))
def jl(p):
    for l in open(p):
        try: yield json.loads(l)
        except json.JSONDecodeError: continue
D = json.load(open(os.path.join(root, "data", "genos_bc.json"))); names = D["names"]
layer = lambda nm: int(nm[1:].split(".")[0]) if nm != "rest" else -1
LAB = {d["key"]: d["label"] for d in jl(os.path.join(root, "runs", "bc_haiku.jsonl")) if d.get("label")}
QI = sorted(p["qi"] for p in json.load(open(os.path.join(root, "data", "rf_prompts.json")))["mapping"]); qix = {q: j for j, q in enumerate(QI)}
G = json.load(open(os.path.join(root, "runs", "rg_result.json"))); RGM = G["scales"]["rate"]["main_effect"]
allid = {}
for s, v in D["sides"].items():
    for j, g in enumerate(v["ids"]): allid[g] = (s, j)
CNT = {s: (np.zeros((len(v["ids"]), len(QI))), np.zeros((len(v["ids"]), len(QI)))) for s, v in D["sides"].items()}; nrep = 0
for r in jl(os.path.join(root, "runs", "bc.jsonl")):
    if r["id"] not in allid: continue
    s, j = allid[r["id"]]; v = LAB.get(f'{r["id"]}|{r["qi"]}|{r["seed"]}'); nrep += 1
    if v is not None: CNT[s][0][j, qix[r["qi"]]] += (v == "REFUSE"); CNT[s][1][j, qix[r["qi"]]] += 1
def pv(t): return 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))
def bh(p, q=0.1):
    p = np.asarray(p); o = np.argsort(p); m = len(p); ok = p[o] <= q * np.arange(1, m + 1) / m; thr = np.nonzero(ok)[0].max() + 1 if ok.any() else 0
    res = np.zeros(m, bool); res[o[:thr]] = True; return res
def spear(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
KS = (6, 12, 24); out = dict(replies=nrep, labelled=len(LAB), sides={}); sb = lambda x: 2 * x / (1 + x)
for side, v in D["sides"].items():
    X = np.array(v["donors"], float); N, m = X.shape; cn = v["candidates"]; K, M = CNT[side]
    keep = M.sum(1) > 0; X, K, M = X[keep], K[keep], M[keep]; N = len(X)
    def ys(cols, scale):
        k, mm = K[:, cols], M[:, cols]
        if scale == "rate":
            with np.errstate(invalid="ignore", divide="ignore"): y = np.nanmean(k / mm, 1)
            return np.where(np.isnan(y), np.nanmean(y), y)
        return np.log((k.sum(1) + .5) / (mm.sum(1) - k.sum(1) + .5))
    X1 = np.hstack([np.ones((N, 1)), X]); PI, PJ = np.triu_indices(m, 1)
    def fit_mains(y):
        b, *_ = np.linalg.lstsq(X1, y, rcond=None); r = y - X1 @ b; s2 = r @ r / (N - m - 1); se = np.sqrt(np.diag(np.linalg.inv(X1.T @ X1)) * s2); return b, se
    def fit_pairs(y):
        c, t = np.zeros(len(PI)), np.zeros(len(PI))
        for k, (i, j) in enumerate(zip(PI, PJ)):
            Z = np.hstack([X1, (X[:, i] * X[:, j])[:, None]]); b, *_ = np.linalg.lstsq(Z, y, rcond=None); r = y - Z @ b
            s2 = r @ r / (N - Z.shape[1]); se = sqrt(np.linalg.inv(Z.T @ Z)[-1, -1] * s2); c[k], t[k] = b[-1], b[-1] / se
        return c, t
    allc = list(range(len(QI))); oc, ec = allc[0::2], allc[1::2]; res = dict(n_genotypes=N, candidates=cn, mean_donors=float(X.sum(1).mean()), scales={})
    sgn = -1.0 if side == "KO" else 1.0          # oriented effect: toward the other parent (KO lowers refusal, KI raises it)
    model = None
    for scale in ("rate", "lg"):
        y = ys(allc, scale); b, se = fit_mains(y); c, t = fit_pairs(y); p = np.array([pv(x) for x in t]); sig = bh(p); si = np.nonzero(sig)[0]
        bo, _ = fit_mains(ys(oc, scale)); be, _ = fit_mains(ys(ec, scale)); co, _ = fit_pairs(ys(oc, scale)); ce, _ = fit_pairs(ys(ec, scale))
        rm = float(np.corrcoef(bo[1:], be[1:])[0, 1]); rp = float(np.corrcoef(co, ce)[0, 1])
        el = np.array([(0 <= layer(cn[i]) <= 10 and layer(cn[j]) >= 11) or (0 <= layer(cn[j]) <= 10 and layer(cn[i]) >= 11) for i, j in zip(PI, PJ)])
        Zj = np.hstack([X1] + [(X[:, PI[k]] * X[:, PJ[k]])[:, None] for k in si]); bj, *_ = np.linalg.lstsq(Zj, y, rcond=None)
        if scale == "lg": model = (bj[0], bj[1:m + 1], [(int(PI[k]), int(PJ[k]), float(w)) for k, w in zip(si, bj[m + 1:])])
        rg = np.array([RGM[x] for x in cn]); top = np.argsort(p)[:20]
        res["scales"][scale] = dict(y_mean=float(y.mean()), y_sd=float(y.std()), intercept=float(b[0]), main=dict(zip(cn, (b[1:]).round(5).tolist())),
            main_se=float(se[1:].mean()), rel_main_split=rm, rel_main_SB=float(sb(rm)), n_sig_pairs_FDR=int(sig.sum()), n_sig_pairs_bonf=int((p < .05 / len(p)).sum()),
            pair_se=float(np.median(np.abs(c / np.where(t == 0, 1, t)))), rel_pair_split=rp,
            fdr_pair_sign_agree=float(np.mean(np.sign(co[si]) == np.sign(ce[si]))) if len(si) else None,
            fdr_pairs=[[cn[PI[k]], cn[PJ[k]], round(float(c[k]), 5), float(p[k])] for k in si[np.argsort(p[si])]][:40],
            top_pairs=[[cn[PI[k]], cn[PJ[k]], round(float(c[k]), 5), float(p[k])] for k in top],
            early_late_share_of_fdr=float(el[si].mean()) if len(si) else None, early_late_mean_pair=float(c[el].mean()) if el.any() else None,
            other_mean_pair=float(c[~el].mean()), early_late_minus_other=float(c[el].mean() - c[~el].mean()) if el.any() else None,
            spearman_vs_RG_mains=spear(sgn * b[1:], rg), n_pairs_sig_signed={"synergy": int(((sgn * c[si]) > 0).sum()), "antagonism": int(((sgn * c[si]) < 0).sum())})
    b0, bm, pr = model
    def pred(S):
        x = np.zeros(m); x[list(S)] = 1; return b0 + x @ bm + sum(w * x[i] * x[j] for i, j, w in pr)
    def obj(S): return -sgn * pred(S)           # minimise: KO wants low refusal, KI high
    def select(k):
        S = []
        while len(S) < k: S.append(min((c for c in range(m) if c not in S), key=lambda c: obj(S + [c])))
        for _ in range(20):
            cur, best = obj(S), None
            for a_ in range(len(S)):
                for c in range(m):
                    if c in S: continue
                    T = S[:a_] + [c] + S[a_ + 1:]; vv = obj(T)
                    if vv < cur - 1e-12: cur, best = vv, T
            if best is None: break
            S = best
        return S
    order = np.argsort(-sgn * bm, kind="stable")
    res["cross_sets"] = {"cross_BC": {str(k): [cn[i] for i in select(k)] for k in KS}, "cross_BC_add": {str(k): [cn[i] for i in order[:k]] for k in KS}}
    res["model_lg"] = dict(n_pairs=len(pr), pred_cross_BC={str(k): float(pred(select(k))) for k in KS}, pred_add={str(k): float(pred(list(order[:k]))) for k in KS})
    out["sides"][side] = res
json.dump(out, open(os.path.join(root, "runs", "bc_result.json"), "w"), indent=1)
for s, r in out["sides"].items():
    for sc in ("rate", "lg"):
        q = r["scales"][sc]; print(s, sc, {k: q[k] for k in ("y_mean", "y_sd", "rel_main_SB", "n_sig_pairs_FDR", "rel_pair_split", "early_late_minus_other", "spearman_vs_RG_mains")})
    print(s, r["cross_sets"])
