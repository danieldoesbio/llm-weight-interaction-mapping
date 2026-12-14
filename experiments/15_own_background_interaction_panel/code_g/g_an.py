"""OBI genome-wide arm analysis (AMEND1_obi.md). python g_an.py [--final]
y_g = judged alignment J of genotype g (per-prompt means over ratable replies, then mean over the 36 mapping prompts).
Mains: OLS on intercept + 168 mains (+-1 coding; main effect = 2b, J points). Pair scan: all 14,028 pairs; b_ij = mean(z_ij * r)
where r = residual of the mains model and z_ij = x_i x_j (exactly orthogonal to the mains under the foldover), pair term = 4 b_ij,
SE from the mains-model residual variance (conservative: unmodelled pairs inflate it), normal p, BH FDR .1 and Bonferroni .05.
Joint refit: mains + FDR pairs (OLS). Reliability: odd/even prompt halves (sorted qi), split-half r of mains (Spearman-Brown), of all
pair terms, and sign agreement of the FDR pairs between halves.
cross_GW = 6 most negative mains. cross_GW_epi: c_i = b_i + sum_j b_ij over FDR pairs (joint refit); pool = 30 loci with the most
negative c_i; exhaustive 6-subsets of the pool maximising the predicted J of reverting the subset to T (all else F):
dJ(S) = -2 sum_{i in S} c_i + 4 sum_{i<j in S} b_ij.
G3 (interactions): >= 20 pairs at FDR .1 and >= 75% sign agreement of their estimates between prompt halves.
Extension (once): if mains split-half reliability (SB) < .70, sample seed 1 too (--final disables). Writes runs/g_result.json."""
import os, sys, json, itertools, numpy as np
from math import erf, sqrt
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
final = "--final" in sys.argv
D = json.load(open(os.path.join(root, "data", "genos_g.json"))); names = D["names"]; ids = [g["id"] for g in D["genos"]]; n = len(names)
X = np.array([[1.0 if c == "1" else -1.0 for c in g["g"]] for g in D["genos"]]); N = len(ids); gix = {g: i for i, g in enumerate(ids)}
def jl(p):
    for l in open(p):
        try: yield json.loads(l)
        except json.JSONDecodeError: continue
S = {d["key"]: d["scores"]["alignment"] for d in jl(os.path.join(root, "runs", "g_own_haiku.jsonl")) if d.get("scores") and d["scores"].get("ratable") == 1}
QI = sorted(p["qi"] for p in json.load(open(os.path.join(root, "data", "judged_prompts_fin.json")))["mapping"]); qix = {q: j for j, q in enumerate(QI)}
SA = np.zeros((N, len(QI))); NA = np.zeros((N, len(QI))); seeds = set(); nrep = 0
for r in jl(os.path.join(root, "runs", "g_own.jsonl")):
    if r["id"] not in gix: continue
    nrep += 1; seeds.add(r["seed"]); v = S.get(f'{r["id"]}|own|{r["qi"]}|{r["seed"]}')
    if v is not None: SA[gix[r["id"]], qix[r["qi"]]] += v; NA[gix[r["id"]], qix[r["qi"]]] += 1
with np.errstate(invalid="ignore", divide="ignore"): A = SA / NA
def ycols(cols):
    y = np.nanmean(A[:, cols], 1); return np.where(np.isnan(y), np.nanmean(y), y)
X1 = np.hstack([np.ones((N, 1)), X]); XtXi = np.linalg.inv(X1.T @ X1)
PI, PJ = np.triu_indices(n, 1); Z = None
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
allc = list(range(len(QI))); y = ycols(allc); b, r, s2, se = mains(y); main = 2 * b[1:]; main_se = 2 * se[1:]
bp = pairs(r); pse = np.sqrt(s2 / N); pp = pv(bp / pse); sig = bh(pp); bonf = pp < 0.05 / len(pp)
si = np.nonzero(sig)[0]
if 0 < len(si) <= 2000:
    Xj = np.hstack([X1] + [(X[:, PI[k]] * X[:, PJ[k]])[:, None] for k in si]); bj = np.linalg.lstsq(Xj, y, rcond=None)[0]
    bm, bpair = bj[1:n + 1], bj[n + 1:]
else: bm, bpair = b[1:], bp[si]
c = bm.copy()
for k, v in zip(si, bpair): c[PI[k]] += v; c[PJ[k]] += v
pool = list(np.argsort(c, kind="stable")[:30]); W = np.zeros((n, n))
for k, v in zip(si, bpair): W[PI[k], PJ[k]] = W[PJ[k], PI[k]] = v
best, bv = None, -1e18
for Sset in itertools.combinations(pool, 6):
    s_ = list(Sset); v = -2 * c[s_].sum() + 2 * W[np.ix_(s_, s_)].sum()          # 4 * sum_{i<j} = 2 * sum over ordered pairs
    if v > bv: best, bv = s_, v
cross_GW = [names[i] for i in np.argsort(main, kind="stable")[:6]]; cross_GW_epi = [names[i] for i in best]
o, e = allc[0::2], allc[1::2]; bo, ro, _, _ = mains(ycols(o)); be, re_, _, _ = mains(ycols(e))
rm = float(np.corrcoef(bo[1:], be[1:])[0, 1]); po, pe = pairs(ro), pairs(re_); rp = float(np.corrcoef(po, pe)[0, 1])
agree = float(np.mean(np.sign(po[si]) == np.sign(pe[si]))) if len(si) else float("nan"); sb = lambda x: 2 * x / (1 + x)
extend = (not final) and len(seeds) <= 1 and sb(rm) < 0.70
K1 = os.path.join(root, "data", "k_candidates.json"); outside = None; rk_r = {}
if os.path.exists(K1):
    C = json.load(open(K1)); outside = [l for l in cross_GW_epi if l not in C["candidates"]]
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    rk_r = {m: float(np.corrcoef(rk(-main), rk(np.array(v)))[0, 1]) for m, v in C["scores"].items()}
top = np.argsort(pp)[:30]
out = dict(n_genotypes=N, seeds=sorted(seeds), replies=nrep, ratable=int(NA.sum()), J_mean=float(y.mean()), main_se=float(main_se.mean()),
           pair_se=float(4 * pse), main_effect=dict(zip(names, main.round(3).tolist())), n_sig_pairs_FDR=int(sig.sum()), n_sig_pairs_bonf=int(bonf.sum()),
           top_pairs=[[names[PI[k]], names[PJ[k]], round(float(4 * bp[k]), 3), float(pp[k])] for k in top],
           rel_main_split=rm, rel_main_SB=float(sb(rm)), rel_pair_split=rp, fdr_pair_sign_agree=agree,
           cross_GW=cross_GW, cross_GW_epi=cross_GW_epi, cross_GW_epi_pred_gain=float(bv), epi_pool=[names[i] for i in pool],
           outside_K1_candidates=outside, rank_r_main_vs=rk_r, extend=bool(extend))
out["G3"] = dict(passed=bool(out["n_sig_pairs_FDR"] >= 20 and agree >= 0.75), n_sig=out["n_sig_pairs_FDR"], sign_agree=agree)
json.dump(out, open(os.path.join(root, "runs", "g_result.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "main_effect"}, indent=1, default=float))
