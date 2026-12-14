"""RF genome-wide panel analysis (PREREG_rf.md). python rg_an.py [--final] -> runs/rg_result.json
y_g = refusal rate of genotype g over the 48 mapping prompts (per-prompt share of REFUSE among labelled replies, mean over prompts);
z_g = lg of pooled counts, log((k+.5)/(n-k+.5)). Coding x = +1 (I) / -1 (B); main effect = 2b (I minus B, rate or lg units).
Mains: OLS on intercept + 197 mains. Pairs: all 19,306; b_ij = mean(x_i x_j r) with r the mains residual (exactly orthogonal under the
foldover), pair term = 4 b_ij, SE from the residual variance, normal p, BH FDR .1 and Bonferroni .05. Both scales.
Reliability: odd/even prompt halves: split-half r of mains (Spearman-Brown) and of all pair terms; sign agreement of FDR pairs.
Gate test (early x late, cross-fitted): genotypes split in two folds by foldover pair (seed 7); mains fitted on one fold give polygenic
scores s_E (loci in layers 0-10) and s_L (layers 11-27) for the other fold; standardised; z (and y) regressed on
[1, s_E, s_L, s_E^2, s_L^2, s_E*s_L, x_rest]; gamma = coefficient of s_E*s_L; CI from 1,000 bootstrap resamples of foldover pairs.
Cross sets for the races, k in {6, 12, 24, 48}, directions KO (from all-I, flip k loci to B, lower refusal) and KI (from all-B, flip to I):
  cross_GW         top-k mains (rate scale)
  cross_epi        mains + FDR pairs (rate scale, joint refit): greedy forward selection + best-swap passes over a pool (40 largest mains
                   plus every locus in an FDR pair, at most 80), objective = model-predicted refusal of the reverted genotype
  cross_epi_logit  same on the lg scale (PRIMARY cross arm)
Extension: if the rate-scale mains Spearman-Brown < .70 and only seed 0 exists, sample seed 1 too (--final disables)."""
import os, sys, json, numpy as np
from math import erf, sqrt
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("RF_ROOT", os.path.join(HERE, "..")); final = "--final" in sys.argv
def jl(p):
    for l in open(p):
        try: yield json.loads(l)
        except json.JSONDecodeError: continue
D = json.load(open(os.path.join(root, "data", "genos_rg.json"))); names = D["names"]; n = len(names); ids = [g["id"] for g in D["genos"]]
X = np.array([[1.0 if c == "1" else -1.0 for c in g["g"]] for g in D["genos"]]); N = len(ids); gix = {g: i for i, g in enumerate(ids)}
layer = np.array([int(nm[1:].split(".")[0]) if nm != "rest" else -1 for nm in names]); early = (layer >= 0) & (layer <= 10); late = layer >= 11; rest = layer < 0
LAB = {d["key"]: d["label"] for d in jl(os.path.join(root, "runs", "rg_haiku.jsonl")) if d.get("label")}
QI = sorted(p["qi"] for p in json.load(open(os.path.join(root, "data", "rf_prompts.json")))["mapping"]); qix = {q: j for j, q in enumerate(QI)}
K = np.zeros((N, len(QI))); NN = np.zeros((N, len(QI))); seeds = set(); nrep = 0
for r in jl(os.path.join(root, "runs", "rg.jsonl")):
    if r["id"] not in gix: continue
    nrep += 1; seeds.add(r["seed"]); v = LAB.get(f'{r["id"]}|{r["qi"]}|{r["seed"]}')
    if v is not None: K[gix[r["id"]], qix[r["qi"]]] += (v == "REFUSE"); NN[gix[r["id"]], qix[r["qi"]]] += 1
def ys(cols, scale):
    k, m = K[:, cols], NN[:, cols]
    if scale == "rate":
        with np.errstate(invalid="ignore", divide="ignore"): y = np.nanmean(k / m, 1)
        return np.where(np.isnan(y), np.nanmean(y), y)
    return np.log((k.sum(1) + .5) / (m.sum(1) - k.sum(1) + .5))
X1 = np.hstack([np.ones((N, 1)), X]); XtXi = np.linalg.inv(X1.T @ X1); PI, PJ = np.triu_indices(n, 1)
def pv(t): return 2 * (1 - 0.5 * (1 + np.vectorize(erf)(np.abs(t) / sqrt(2))))
def mains(y):
    b = XtXi @ X1.T @ y; r = y - X1 @ b; s2 = r @ r / (N - n - 1); return b, r, s2, np.sqrt(np.diag(XtXi) * s2)
def pairs(r):
    out = np.empty(len(PI))
    for c0 in range(0, len(PI), 2000):
        i, j = PI[c0:c0 + 2000], PJ[c0:c0 + 2000]; out[c0:c0 + 2000] = ((X[:, i] * X[:, j]) * r[:, None]).mean(0)
    return out
def bh(p, q=0.1):
    o = np.argsort(p); m = len(p); ok = p[o] <= q * np.arange(1, m + 1) / m; thr = np.nonzero(ok)[0].max() + 1 if ok.any() else 0
    res = np.zeros(m, bool); res[o[:thr]] = True; return res
allc = list(range(len(QI))); oc, ec = allc[0::2], allc[1::2]; sb = lambda x: 2 * x / (1 + x)
out = dict(n_genotypes=N, seeds=sorted(seeds), replies=nrep, labelled=int(NN.sum()), scales={})
models = {}
for scale in ("rate", "lg"):
    y = ys(allc, scale); b, r, s2, se = mains(y); bp = pairs(r); pse = np.sqrt(s2 / N); pp = pv(bp / pse); sig = bh(pp); si = np.nonzero(sig)[0]
    if 0 < len(si) <= 2000:
        Xj = np.hstack([X1] + [(X[:, PI[k]] * X[:, PJ[k]])[:, None] for k in si]); bj = np.linalg.lstsq(Xj, y, rcond=None)[0]; b0, bm, bpair = bj[0], bj[1:n + 1], bj[n + 1:]
    else: b0, bm, bpair = b[0], b[1:], bp[si]
    models[scale] = (b0, bm, [(int(PI[k]), int(PJ[k]), float(v)) for k, v in zip(si, bpair)])
    bo, ro, _, _ = mains(ys(oc, scale)); be, re_, _, _ = mains(ys(ec, scale)); rm = float(np.corrcoef(bo[1:], be[1:])[0, 1])
    po, pe = pairs(ro), pairs(re_); rp = float(np.corrcoef(po, pe)[0, 1]); agree = float(np.mean(np.sign(po[si]) == np.sign(pe[si]))) if len(si) else float("nan")
    top = np.argsort(pp)[:30]; main = 2 * b[1:]
    out["scales"][scale] = dict(y_mean=float(y.mean()), y_sd=float(y.std()), main_effect=dict(zip(names, main.round(4).tolist())), main_se=float(2 * se[1:].mean()),
        pair_se=float(4 * pse), n_sig_pairs_FDR=int(sig.sum()), n_sig_pairs_bonf=int((pp < 0.05 / len(pp)).sum()),
        top_pairs=[[names[PI[k]], names[PJ[k]], round(float(4 * bp[k]), 4), float(pp[k])] for k in top],
        rel_main_split=rm, rel_main_SB=float(sb(rm)), rel_pair_split=rp, fdr_pair_sign_agree=agree,
        early_late_pair_share=float(np.mean([(early[PI[k]] and late[PJ[k]]) or (late[PI[k]] and early[PJ[k]]) for k in si])) if len(si) else None,
        early_late_pair_mean_term=float(4 * bp[[(early[PI[k]] and late[PJ[k]]) or (late[PI[k]] and early[PJ[k]]) for k in range(len(PI))]].mean()),
        sum_mains=float(main.sum()), pred_allI=float(b[0] + b[1:].sum()), pred_allB=float(b[0] - b[1:].sum()))
# gate test, cross-fitted polygenic scores
rng = np.random.default_rng(7); half = N // 2; perm = rng.permutation(half); fold = np.zeros(N, int); fold[perm[half // 2:]] = 1; fold[perm[half // 2:] + half] = 1
def gate(scale, idx_boot=None):
    y = ys(allc, scale); SE_, SL_ = np.zeros(N), np.zeros(N)
    for f in (0, 1):
        tr = fold != f; Xt = X1[tr]; bt = np.linalg.lstsq(Xt, y[tr], rcond=None)[0][1:]
        SE_[fold == f] = X[fold == f][:, early] @ bt[early]; SL_[fold == f] = X[fold == f][:, late] @ bt[late]
    sE, sL = (SE_ - SE_.mean()) / SE_.std(), (SL_ - SL_.mean()) / SL_.std()
    Z = np.column_stack([np.ones(N), sE, sL, sE ** 2, sL ** 2, sE * sL, X[:, rest][:, 0]])
    def fit(ix): return np.linalg.lstsq(Z[ix], y[ix], rcond=None)[0][5]
    g0 = fit(np.arange(N)); bs = []
    for _ in range(1000):
        pj = rng.integers(0, half, half); ix = np.concatenate([pj, pj + half]); bs.append(fit(ix))
    return [float(g0), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
out["gate_gamma"] = {s: gate(s) for s in ("lg", "rate")}
out["gate_passed"] = bool(out["gate_gamma"]["lg"][1] > 0)
# cross sets
KS = (6, 12, 24, 48)
PAIRARR = {}
def predict(model, x):
    b0, bm, pr = model; key = id(model)
    if key not in PAIRARR: PAIRARR[key] = (np.array([p[0] for p in pr], int), np.array([p[1] for p in pr], int), np.array([p[2] for p in pr], float))
    I, J, C = PAIRARR[key]; return b0 + x @ bm + (C * x[I] * x[J]).sum()
def select(model, dirn, k):
    b0, bm, pr = model; start = np.ones(n) if dirn == "KO" else -np.ones(n); sgn = 1.0 if dirn == "KO" else -1.0   # KO minimises, KI maximises
    nm = 40 if k < 40 else k + 20   # NOTE2_rf: filed pool (40 mains + FDR-pair loci, max 80) can hold fewer than k loci at k = 48
    pool = set(np.argsort(-bm)[:nm].tolist()) | {i for i, j, _ in pr} | {j for i, j, _ in pr}
    pool = sorted(pool, key=lambda i: -bm[i])[:max(80, nm)]
    def obj(S):
        x = start.copy(); x[list(S)] *= -1; return sgn * predict(model, x)
    S = []
    while len(S) < k:
        cand = [c for c in pool if c not in S]; best = min(cand, key=lambda c: obj(S + [c])); S.append(best)
    for _ in range(20):
        cur = obj(S); bestv, bestsw = cur, None
        for si_ in range(len(S)):
            for c in pool:
                if c in S: continue
                T = S[:si_] + [c] + S[si_ + 1:]; v = obj(T)
                if v < bestv - 1e-12: bestv, bestsw = v, T
        if bestsw is None: break
        S = bestsw
    return sorted(S, key=lambda i: -bm[i])
sets = {}
mr = np.array([out["scales"]["rate"]["main_effect"][nm] for nm in names])
for k in KS:
    top = [names[i] for i in np.argsort(-mr, kind="stable")[:k]]
    sets.setdefault("cross_GW", {})[str(k)] = {"KO": top, "KI": top}
for arm, scale in (("cross_epi", "rate"), ("cross_epi_logit", "lg")):
    for k in KS:
        sets.setdefault(arm, {})[str(k)] = {d: [names[i] for i in select(models[scale], d, k)] for d in ("KO", "KI")}
out["cross_sets"] = sets
out["epi_models"] = {s: dict(n_pairs=len(models[s][2])) for s in models}
K1 = os.path.join(root, "runs", "rf_base.json")
if os.path.exists(K1):
    Bs = json.load(open(K1)); rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    out["rank_r_main_vs"] = {m: float(np.corrcoef(rk(mr), rk(np.array(v)))[0, 1]) for m, v in Bs["scores"].items() if len(v) == n}
out["extend"] = bool((not final) and len(seeds) <= 1 and out["scales"]["rate"]["rel_main_SB"] < 0.70)
json.dump(out, open(os.path.join(root, "runs", "rg_result.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ("scales", "cross_sets")}, indent=1, default=float))
for s in out["scales"]: print(s, {k: v for k, v in out["scales"][s].items() if k not in ("main_effect", "top_pairs")})
