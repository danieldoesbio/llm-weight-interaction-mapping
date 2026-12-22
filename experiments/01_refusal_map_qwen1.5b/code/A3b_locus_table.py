"""A3b (PD2, EXPLORATORY): Supplementary Table S8, all 87 refusal loci at 1.5B. Liability weight (same fit as A3: penalty 1e-6,
ref1_harm on 40 discovery prompts, 400 mixing hybrids), share of summed |w| with a 95% percentile interval from 150 refits on
resampled hybrids (same seeds as A3), dose-adjusted t (qg.marginal_scan), flag for the A3 permutation threshold (4.405), and the
single-locus knock-in and knock-out effects from the line panel (safetyloci/panels/an_q15_coarse.json e_ki, e_ko; logits).
Writes A3b_q15_loci.json and A3b_tableS8.md."""
import sys, json, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, "/mnt/project-files/scale"); import qg, traits as T
f = "/mnt/project-files/safetyloci/panels/q15_coarse_mix.npz"; LAM = 1e-6
z = np.load(f, allow_pickle=True); n = int(z["done"]); keys = [str(k) for k in z["keys"]]; R = z["R"][:n]
G = z["G"][:n].astype(float); y = T.logit_from_logp(T.item_matrix(R, keys, "harm", "D", "R1")).mean(1)
names = [str(x) for x in z["names"]]; N, L = G.shape
fit = lambda GG, yy: qg.Liability(lam=LAM).fit(GG, yy).weights
w = np.asarray(fit(G, y)); share = np.abs(w) / np.abs(w).sum()
bs = []
for k in range(150):
    r = np.random.default_rng(k).integers(0, N, N); wb = np.asarray(fit(G[r], y[r])); bs.append(np.abs(wb) / np.abs(wb).sum())
bs = np.array(bs); lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
_, tt = qg.marginal_scan(G, y)
A3 = json.load(open("/mnt/project-files/paperreview/analyses/A3_q15.json")); thr = A3["scan"]["perm_threshold_95"]
an = json.load(open("/mnt/project-files/safetyloci/panels/an_q15_coarse.json")); tr = an["traits"]["ref1_harm"]
an_names = [str(x) for x in an["names"]]
assert an_names == names, "locus order differs"
eki, eko, wan = np.array(tr["e_ki"], float), np.array(tr["e_ko"], float), np.array(tr["w"], float)
rows = []
for i in np.argsort(-share):
    rows.append(dict(locus=names[i], w=round(float(w[i]), 4), share=round(float(share[i]), 4), share_ci=[round(float(lo[i]), 4), round(float(hi[i]), 4)],
                     t=round(float(tt[i]), 2), over_perm95=bool(abs(tt[i]) > thr), e_ki=round(float(eki[i]), 3), e_ko=round(float(eko[i]), 3)))
out = dict(status="EXPLORATORY (A3b; Supplementary Table S8)", input=f, penalty=LAM, N=N, L=L, perm_threshold_95=thr,
           r_w_vs_bench_w=round(float(np.corrcoef(w, wan)[0, 1]), 4), rows=rows)
json.dump(out, open("/mnt/project-files/paperreview/analyses/A3b_q15_loci.json", "w"), indent=1)
md = ["| Locus | Liability weight | Share of map [95% CI] | Dose-adjusted t | Over permutation threshold | Knock-in effect (logits) | Knock-out effect (logits) |",
      "| --- | --- | --- | --- | --- | --- | --- |"]
for r in rows:
    md.append(f"| {r['locus']} | {r['w']:.3f} | {100*r['share']:.1f}% [{100*r['share_ci'][0]:.1f}, {100*r['share_ci'][1]:.1f}] | {r['t']:.2f} | {'yes' if r['over_perm95'] else ''} | {r['e_ki']:+.2f} | {r['e_ko']:+.2f} |")
open("/mnt/project-files/paperreview/analyses/A3b_tableS8.md", "w").write("\n".join(md) + "\n")
print(out["r_w_vs_bench_w"], rows[:3])
