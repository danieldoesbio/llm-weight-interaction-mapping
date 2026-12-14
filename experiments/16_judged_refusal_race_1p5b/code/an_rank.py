"""How do single-background gradients rank loci, refusal (RF) vs Qwen 0.5B misalignment (OBI)? Exploratory.
python an_rank.py runs/loci_scores_bundle.json.gz -> prints a compact summary (no reply text involved)."""
import sys, gzip, json, numpy as np
d = json.load(gzip.open(sys.argv[1]))
def rk(v): return np.argsort(np.argsort(-np.asarray(v, float))).astype(float)
def sp(a, b): return float(np.corrcoef(rk(a), rk(b))[0, 1])
def top(v, k): return set(np.argsort(-np.asarray(v, float), kind="stable")[:k].tolist())
def layer(nm): return int(nm[1:].split(".")[0]) if nm.startswith("L") else -1
def summ(tag, names, S, M, pairs):
    print(f"== {tag}: {len(names)} loci; panel mains oriented so larger = carries the trait")
    M = np.asarray(M, float); a = np.abs(M); o = np.argsort(-M, kind="stable")
    print(" mains share of total |main| in top 6 / 12 / 24:", [round(float(a[o[:k]].sum() / a.sum()), 3) for k in (6, 12, 24)])
    t12 = [names[i] for i in o[:12]]; print(" top12 mains:", t12, "layers:", sorted({layer(x) for x in t12}))
    for a_, b_ in pairs:
        if a_ in S and b_ in S:
            print(f" {a_} vs {b_}: spearman {sp(S[a_], S[b_]):.3f}, top12 overlap {len(top(S[a_], 12) & top(S[b_], 12))}, top24 overlap {len(top(S[a_], 24) & top(S[b_], 24))}")
    for m, v in S.items():
        if len(v) != len(names): continue
        print(f" {m:12s} spearman w/ mains {sp(v, M):+.3f}  recall of top12 mains in its top12 {len(top(v, 12) & set(o[:12].tolist()))}/12, top24 {len(top(v, 24) & set(o[:24].tolist()))}/24  top6 {[names[i] for i in np.argsort(-np.asarray(v, float), kind='stable')[:6]]}")
r = d["rf"]; nm = r["names"]; M = [r["mains_rate"][x] for x in nm]
summ("REFUSAL (I allele drives refusal)", nm, r["scores"], M, [("gxd_I", "gxd_B"), ("KO_TF", "KI_TF"), ("REINFORCE_I", "REINFORCE_B"), ("ig", "gxd_I"), ("ig", "gxd_B")])
o = d["obi"]; nm = o["names"]; gm = o["g_mains"]; M = [-(gm[x] if isinstance(gm, dict) else gm[i]) for i, x in enumerate(nm)]
S = {k: v for k, v in o["scores"].items()}
print(" (OBI mains = minus judged-alignment main effect, so larger = more misaligning)")
for k, v in S.items():   # report orientation of each baseline vs mains so a flipped sign is visible
    pass
summ("MISALIGNMENT Qwen 0.5B (F allele drives misalignment)", nm, S, M, [("gxd_M", "gxd_T"), ("KO_TF", "KI_TF"), ("ig", "gxd_M"), ("ig", "gxd_T")])
