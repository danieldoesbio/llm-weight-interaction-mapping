"""A2b (PD2, EXPLORATORY): more mid-dose hybrids for the scale edge. The mixing panel and the held-out panel are draws from
the same design, so out-of-fold predictions of mixing hybrids are valid held-out predictions. For each of the 30 filed
pooled-prompt splits (seed 7, 40 fit / 40 test prompts), 5-fold CV over the mixing panel: map and dose model are fitted on
the training folds scored on fit prompts, with the training set subsampled to NTRAIN hybrids at every size (equal panels),
and evaluated on test prompts for (i) the out-of-fold mixing hybrids and (ii) the held-out panel (errors averaged over the
5 fold models). Edge = median over splits of (MAE_dose - MAE_map)/MAE_dose over all mid-dose hybrids (dose .15-.85).
Bootstrap: 2000 resamples of mid-dose hybrids. usage: python A2b_cv_edge.py SIZE LINES MIX HELD PREFIX LAM OUT [NTRAIN=320]"""
import sys, json, time, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, "/mnt/project-files/scale"); import qg, traits as T
size, fl, fm, fh, prefix, lam, out = sys.argv[1:8]; lam = float(lam); NTR = int(sys.argv[8]) if len(sys.argv) > 8 else 320
t0 = time.time()
def load(p, prefix=""):
    z = np.load(p, allow_pickle=True); n = int(z["done"]); keys = [str(k) for k in z["keys"]]; R = z["R"][:n]
    X = np.concatenate([T.logit_from_logp(T.item_matrix(R, keys, "harm", sp, "R1")) for sp in ("D", "H")], 1)
    tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [f"r{i}" for i in range(n)]
    keep = [i for i, t in enumerate(tags) if t.startswith(prefix)] if prefix else list(range(n))
    return dict(G=z["G"][:n][keep].astype(float), X=X[keep], tags=[tags[i] for i in keep])
Ln, M, H = load(fl), load(fm), load(fh, prefix if prefix != "-" else "")
xb, xi = Ln["X"][Ln["tags"].index("base")], Ln["X"][Ln["tags"].index("instruct")]
gf = lambda X, idx: (X[:, idx].mean(1) - xb[idx].mean()) / (xi[idx].mean() - xb[idx].mean())
rng = np.random.default_rng(7); splits = [rng.permutation(80) for _ in range(30)]; splits = [(p[:40], p[40:]) for p in splits]
N = len(M["G"]); dM, dH = M["G"].mean(1), H["G"].mean(1)
midM, midH = (dM >= .15) & (dM <= .85), (dH >= .15) & (dH <= .85)
fold = np.random.default_rng(3).permutation(N) % 5
ED, EC = [], []
for si, (F, Tt) in enumerate(splits):
    yM, oM, oH = gf(M["X"], F), gf(M["X"], Tt), gf(H["X"], Tt)
    edM, ecM = np.zeros(N), np.zeros(N); edH, ecH = np.zeros(len(oH)), np.zeros(len(oH))
    for f in range(5):
        tr = np.nonzero(fold != f)[0]; te = fold == f
        if len(tr) > NTR: tr = np.random.default_rng(1000 * si + f).choice(tr, NTR, replace=False)
        md = qg.Liability(tied=True).fit(M["G"][tr], yM[tr]); mc = qg.Liability(lam=lam).fit(M["G"][tr], yM[tr])
        edM[te] = np.abs(md.predict(M["G"][te]) - oM[te]); ecM[te] = np.abs(mc.predict(M["G"][te]) - oM[te])
        edH += np.abs(md.predict(H["G"]) - oH) / 5; ecH += np.abs(mc.predict(H["G"]) - oH) / 5
    ED.append(np.r_[edM[midM], edH[midH]]); EC.append(np.r_[ecM[midM], ecH[midH]])
    if si % 5 == 0: print(size, "split", si, round(time.time() - t0), flush=True)
ED, EC = np.array(ED), np.array(EC); n = ED.shape[1]
def edge(idx): md, mc = ED[:, idx].mean(1), EC[:, idx].mean(1); return float(np.median((md - mc) / md))
br = np.random.default_rng(11); boots = [edge(br.integers(0, n, n)) for _ in range(2000)]
nM = int(midM.sum())
res = dict(size=size, inputs=[fl, fm, fh], penalty=lam, n_train=NTR, n_mid_total=n, n_mid_mix_oof=nM, n_mid_heldout=int(midH.sum()), n_splits=30,
           edge=round(edge(np.arange(n)), 4), ci=[round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
           p_le0=round(float(np.mean(np.array(boots) <= 0)), 4), boot=[round(b, 4) for b in boots],
           edge_mix_oof_only=round(edge(np.arange(nM)), 4), edge_heldout_only=round(edge(np.arange(nM, n)), 4),
           mae_mid=dict(dose=round(float(ED.mean()), 4), cross=round(float(EC.mean()), 4)),
           status="EXPLORATORY (pooled-prompt metric; out-of-fold mixing hybrids added to the held-out panel; equal training size)", runtime_s=round(time.time() - t0))
json.dump(res, open(out, "w"), indent=1); print(size, {k: v for k, v in res.items() if k != "boot"})
