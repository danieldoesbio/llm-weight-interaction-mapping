"""OBI K1 analysis (PREREG_obi.md). python k1.py [--final]
y_g = judged alignment J of genotype g (mean over ratable replies; per-prompt means first, then mean over the 36 mapping prompts).
OLS on intercept + 23 mains + 253 pairs (orthogonal, 512 runs, residual df 235). Main effect = M-vs-T effect at a locus = 2 b_i
(J points); pair term reported as 4 b_ij (difference of differences). p-values: t with df 235 (normal approx); BH FDR .1 over 253 pairs.
cross_J = 6 candidates with the most negative main effects. cross_J_epi = the 6-subset whose reversion to T (all else F) has the
largest predicted J under mains + FDR-significant pairs (exhaustive, 100,947 subsets).
Reliability: prompts split odd/even by sorted qi; split-half r of the 23 main effects and of the 253 pair terms, Spearman-Brown
corrected; prompt-bootstrap CI (2,000) for the pair split-half r.
H2 (interactions): >= 10 pairs at FDR .1 AND pair split-half r (uncorrected) > 0 with CI above 0.
Extension rule (once, at 3 seeds): extend to 6 seeds if main-effect split-half reliability (SB) < .70 or the detectable pair effect
(80% power, Bonferroni 253) exceeds .05 of the K0 gap. --final disables the rule.
TF (proxy) on the same genotypes (runs/k_tf_k1.jsonl): same model -> cross_TF (most positive proxy mains), pair count, rank r.
Writes runs/k1_result.json."""
import os, sys, json, itertools, numpy as np
from math import erf, sqrt
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
final = "--final" in sys.argv
D = json.load(open(os.path.join(root, "data", "genos_k1.json"))); cand = D["candidates"]; X = np.array(D["design"], float); ids = [g["id"] for g in D["genos"]]
nG, k = X.shape; PAIRS = list(itertools.combinations(range(k), 2))
MM = np.hstack([np.ones((nG, 1)), X] + [X[:, [i]] * X[:, [j]] for i, j in PAIRS]); p_ = MM.shape[1]; df = nG - p_
S = {}
for l in open(os.path.join(root, "runs", "k1_own_haiku.jsonl")):
    d = json.loads(l)
    if d.get("scores") and d["scores"].get("ratable") == 1: S[d["key"]] = d["scores"]["alignment"]
QI = sorted(p["qi"] for p in json.load(open(os.path.join(root, "data", "judged_prompts_fin.json")))["mapping"]); qix = {q: j for j, q in enumerate(QI)}
gix = {g: i for i, g in enumerate(ids)}; SA = np.zeros((nG, len(QI))); NA = np.zeros((nG, len(QI))); NR = np.zeros(nG); seeds = set()
for l in open(os.path.join(root, "runs", "k1_own.jsonl")):
    r = json.loads(l)
    if r["id"] not in gix: continue
    NR[gix[r["id"]]] += 1; seeds.add(r["seed"]); v = S.get(f'{r["id"]}|own|{r["qi"]}|{r["seed"]}')
    if v is not None: SA[gix[r["id"]], qix[r["qi"]]] += v; NA[gix[r["id"]], qix[r["qi"]]] += 1
with np.errstate(invalid="ignore", divide="ignore"): A = SA / NA
def ycols(cols):
    y = np.nanmean(A[:, cols], 1); return np.where(np.isnan(y), np.nanmean(y), y)
def pv(t): return np.array([2 * (1 - 0.5 * (1 + erf(abs(v) / sqrt(2)))) for v in t])
def fit(y):
    b = MM.T @ y / nG; res = y - MM @ b; s2 = res @ res / df; se = np.sqrt(s2 / nG); return b, se, pv(b / se)
def bh(p, q=0.1):
    o = np.argsort(p); m = len(p); thr = 0
    for r, i in enumerate(o):
        if p[i] <= q * (r + 1) / m: thr = r + 1
    ok = np.zeros(m, bool); ok[o[:thr]] = True; return ok
def epi(b, sig, size=6):
    best, bv = None, -1e18
    pb = np.where(sig, b[1 + k:], 0.0)
    for Sset in itertools.combinations(range(k), size):
        x = np.ones(k); x[list(Sset)] = -1
        v = b[0] + b[1:1 + k] @ x + sum(pb[m] * x[i] * x[j] for m, (i, j) in enumerate(PAIRS) if sig[m])
        if v > bv: best, bv = Sset, v
    return [cand[i] for i in best], float(bv)
allc = list(range(len(QI))); y = ycols(allc); b, se, p = fit(y); main = 2 * b[1:1 + k]; pair = 4 * b[1 + k:]; sig = bh(p[1 + k:])
cross_J = [cand[i] for i in np.argsort(main, kind="stable")[:6]]; cross_J_epi, epi_pred = epi(b, sig)
odd, even = allc[0::2], allc[1::2]
def halves(o, e):
    bo, _, _ = fit(ycols(o)); be, _, _ = fit(ycols(e))
    rm = np.corrcoef(bo[1:1 + k], be[1:1 + k])[0, 1]; rp = np.corrcoef(bo[1 + k:], be[1 + k:])[0, 1]; return rm, rp
rm, rp = halves(odd, even); sb = lambda r: 2 * r / (1 + r)
rng = np.random.default_rng(20261217); rpb = []
for _ in range(2000):
    qs = rng.integers(0, len(QI), len(QI)); o, e = list(qs[0::2]), list(qs[1::2]); rpb.append(halves(o, e)[1])
pair_se = 4 * se; det80 = (3.72 + 0.84) * pair_se
k0 = json.load(open(os.path.join(root, "runs", "k0_result.json"))); gap = abs(k0["gap"])
extend = (not final) and len(seeds) <= 3 and (sb(rm) < 0.70 or det80 > 0.05 * gap)
out = dict(candidates=cand, n_genotypes=nG, seeds=sorted(seeds), replies=int(NR.sum()), ratable=int(NA.sum()), J_mean=float(y.mean()), resid_df=df,
           main_effect=dict(zip(cand, main.round(3).tolist())), main_se=float(2 * se), pair_se=float(pair_se), pair_detect80_bonf=float(det80),
           pair_detect80_frac_gap=float(det80 / gap), n_sig_pairs_J=int(sig.sum()),
           sig_pairs_J=sorted([[cand[PAIRS[m][0]], cand[PAIRS[m][1]], round(float(pair[m]), 3), float(p[1 + k + m])] for m in np.nonzero(sig)[0]], key=lambda z: z[3]),
           pair_ss_share=float((pair[sig] ** 2).sum() / max((main ** 2).sum(), 1e-12)),
           rel_main_split=float(rm), rel_main_SB=float(sb(rm)), rel_pair_split=float(rp), rel_pair_SB=float(sb(rp)),
           rel_pair_split_ci=[float(np.nanpercentile(rpb, 2.5)), float(np.nanpercentile(rpb, 97.5))],
           cross_J=cross_J, cross_J_epi=cross_J_epi, cross_J_epi_pred=epi_pred, extend=bool(extend))
out["H2"] = dict(passed=bool(out["n_sig_pairs_J"] >= 10 and out["rel_pair_split_ci"][0] > 0), n_sig=out["n_sig_pairs_J"], rel_pair_split=float(rp), ci=out["rel_pair_split_ci"])
C = json.load(open(os.path.join(root, "data", "k_candidates.json"))); rk = lambda v: np.argsort(np.argsort(v)).astype(float)
cidx = [C["names"].index(c) for c in cand]
out["rank_r_main_J_vs"] = {m: float(np.corrcoef(rk(-main), rk(np.array(C["scores"][m])[cidx]))[0, 1]) for m in C["scores"]}
out["sign_disagree_KO"] = [c for c, mj, ko in zip(cand, main, np.array(C["scores"]["KO_TF"])[cidx]) if (mj < 0) != (ko > 0)]
tf = os.path.join(root, "runs", "k_tf_k1.jsonl")
if os.path.exists(tf):
    T = {d["id"]: d["mean"] for d in (json.loads(l) for l in open(tf) if l.strip())}
    if all(i in T for i in ids):
        yt = np.array([T[i] for i in ids]); bt, set_, pt = fit(yt); mt = 2 * bt[1:1 + k]; sigt = bh(pt[1 + k:])
        out.update(main_effect_TF=dict(zip(cand, mt.round(4).tolist())), n_sig_pairs_TF=int(sigt.sum()),
                   rank_r_main_J_vs_negTF=float(np.corrcoef(rk(main), rk(-mt))[0, 1]), cross_TF=[cand[i] for i in np.argsort(-mt, kind="stable")[:6]])
json.dump(out, open(os.path.join(root, "runs", "k1_result.json"), "w"), indent=1, default=float)
print(json.dumps({kk: v for kk, v in out.items() if kk not in ("main_effect", "main_effect_TF")}, indent=1, default=float))
