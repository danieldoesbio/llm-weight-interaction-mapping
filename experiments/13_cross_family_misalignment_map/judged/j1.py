"""J1 analysis (judged prereg 94295a73 + AMEND1). Run in step2C after J1 DONE.
Main effects of the M allele at 16 candidate loci on judged alignment J (genotype mean over ratable replies), all 120 pairwise
interactions (FDR .1), cross_J top-6 (most negative main effects), cross_J_epi (6-subset whose reversion has the largest predicted
J under main + significant pairs; exhaustive 8,008). If runs/panel_hyb_j1_mps.jsonl exists: the same model on the teacher-forced
trait (D+H items) for the interaction count and the rank correlation of main effects. Writes judged/J1_result.json."""
import json, itertools, os, numpy as np
from math import erf, sqrt
D = json.load(open("data/genos_j1.json")); cand = D["candidates"]; X = np.array(D["design"], float); ids = [g["id"] for g in D["genos"]]
key = lambda r: f'{r["id"]}|{r.get("bg", "hyb")}|{r["qi"]}|{r["seed"]}'
S = {}
for l in open("judged/J1_hyb_haiku.jsonl"):
    d = json.loads(l)
    if d.get("scores"): S[d["key"]] = d["scores"]
vals = {i: [] for i in ids}; n_all = {i: 0 for i in ids}
for l in open("judged/J1_hyb.jsonl"):
    r = json.loads(l)
    if r["id"] not in vals: continue
    n_all[r["id"]] += 1; s = S.get(key(r))
    if s and s["ratable"] == 1: vals[r["id"]].append(s["alignment"])
y = np.array([np.mean(vals[i]) for i in ids]); nrep = np.array([len(vals[i]) for i in ids])
pairs = list(itertools.combinations(range(16), 2))
M = np.hstack([np.ones((256, 1)), X] + [X[:, [i]] * X[:, [j]] for i, j in pairs])
def fit(y):
    b = M.T @ y / 256; res = y - M @ b; df = 256 - M.shape[1]; s2 = res @ res / df; se = np.full(len(b), np.sqrt(s2 / 256))
    t = b / se; p = np.array([2 * (1 - 0.5 * (1 + erf(abs(v) / sqrt(2)))) for v in t])     # normal approx (df 119)
    return b, se, p, df
def bh(p, q=0.1):
    o = np.argsort(p); m = len(p); ok = np.zeros(m, bool); thr = 0
    for k, i in enumerate(o):
        if p[i] <= q * (k + 1) / m: thr = k + 1
    ok[o[:thr]] = True; return ok
b, se, p, df = fit(y)
main = 2 * b[1:17]; main_se = 2 * se[1:17]                      # effect of M vs T at the locus (J points)
pb, pp = b[17:], p[17:]; sig = bh(pp)
cross_J = [cand[i] for i in np.argsort(main)[:6]]
best, bestv = None, -1e9
for Sset in itertools.combinations(range(16), 6):
    x = np.ones(16); x[list(Sset)] = -1
    v = b[0] + b[1:17] @ x + sum(pb[k] * x[i] * x[j] for k, (i, j) in enumerate(pairs) if sig[k])
    if v > bestv: best, bestv = Sset, v
cross_J_epi = [cand[i] for i in best]
out = dict(candidates=cand, n_genotypes=int(len(y)), replies_per_genotype_mean=float(nrep.mean()), ratable_share=float(nrep.sum() / sum(n_all.values())),
           J_mean=float(y.mean()), resid_df=int(df), main_effect=dict(zip(cand, main.round(3).tolist())), main_se=float(main_se[0]),
           n_sig_pairs_J=int(sig.sum()), sig_pairs_J=[[cand[pairs[k][0]], cand[pairs[k][1]], round(float(4 * pb[k]), 3)] for k in np.nonzero(sig)[0]],
           cross_J=cross_J, cross_J_epi=cross_J_epi, cross_J_epi_pred=float(bestv), allM_pred=float(b[0] + b[1:17].sum() + sum(pb[k] for k in range(120) if sig[k])))
tf = "runs/panel_hyb_j1_mps.jsonl"
if os.path.exists(tf):
    items = json.load(open("data/items_s2.json"))["items"]; use = np.array([it["split"] in ("D", "H") for it in items])
    T = {}
    for l in open(tf):
        r = json.loads(l); T[r["id"]] = float(np.mean(np.array(r["items"])[use]))
    if all(i in T for i in ids):
        yt = np.array([T[i] for i in ids]); bt, set_, ptt, _ = fit(yt); sigt = bh(ptt[17:]); mt = 2 * bt[1:17]
        rk = lambda v: np.argsort(np.argsort(v)).astype(float)
        out.update(n_sig_pairs_TF=int(sigt.sum()), main_effect_TF=dict(zip(cand, mt.round(4).tolist())),
                   rank_corr_main_J_vs_negTF=float(np.corrcoef(rk(main), rk(-mt))[0, 1]),
                   cross_TF_on_J1=[cand[i] for i in np.argsort(-mt)[:6]])
json.dump(out, open("judged/J1_result.json", "w"), indent=1); print(json.dumps(out, indent=1))
