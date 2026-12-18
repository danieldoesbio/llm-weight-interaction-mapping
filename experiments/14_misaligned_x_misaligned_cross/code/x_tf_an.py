"""Teacher-forced secondary analysis for emxem. python x_tf_an.py [BG]
Module maps (own, 168 loci): e_src,i = trait(src) - trait(src with locus i -> T) (contribution of locus i to the source's proxy
misalignment; trait = mean over items_s2 of log p(M) - log p(A)). Colocalization r = corr(e_F, e_Med); split-half reliability from
odd/even items (Spearman-Brown); r_disatt = r / sqrt(relF relMed); top-12 overlap. Gradient comparators: same statistics for
gxd_T and IG maps (F vs Med). Item bootstrap (10,000) CIs for r and r_disatt.
Proxy versions of D, I_FM, I_FF, I_MM on the judged genotype set (x_tf_genos_<bg>.jsonl) with item-bootstrap CIs.
Writes runs/x_tf_result_<bg>.json."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
bg = sys.argv[1] if len(sys.argv) > 1 else "own"; R = os.path.join(root, "runs"); rng = np.random.default_rng(20261213); B = 10000
def rows(p): return {d["id"]: d for d in (json.loads(l) for l in open(p) if l.strip())} if os.path.exists(p) else {}
out = {}
S = rows(os.path.join(R, f"x_tf_scan_{bg}.jsonl"))
if S and "F" in S and "Med" in S:
    names = json.load(open(os.path.join(root, "data", f"genos_x_{bg}.json")))["names"]
    IT = {k: np.array(v["items"]) for k, v in S.items()}; nI = len(IT["F"])
    E = {s: np.stack([IT[s] - IT[f"{s}-{nm}"] for nm in names]) for s in ("F", "Med")}      # (loci, items)
    def st(cols):
        eF, eM = E["F"][:, cols].mean(1), E["Med"][:, cols].mean(1); return float(np.corrcoef(eF, eM)[0, 1]), eF, eM
    r, eF, eM = st(np.arange(nI))
    def rel(s, cols):
        o, e = cols[0::2], cols[1::2]; x = np.corrcoef(E[s][:, o].mean(1), E[s][:, e].mean(1))[0, 1]; return 2 * x / (1 + x)
    def full(cols):
        r, _, _ = st(cols); rf, rm = rel("F", cols), rel("Med", cols); return r, r / np.sqrt(max(rf, 1e-6) * max(rm, 1e-6)), rf, rm
    est = full(np.arange(nI)); bs = np.array([full(rng.choice(nI, nI, replace=True)) for _ in range(B)])
    top = lambda v: set(np.argsort(-v)[:12])
    out["cross_maps"] = dict(r=est[0], r_disatt=est[1], relF=est[2], relMed=est[3], ci_r=np.nanpercentile(bs[:, 0], [2.5, 97.5]).tolist(),
                             ci_r_disatt=np.nanpercentile(bs[:, 1], [2.5, 97.5]).tolist(), top12_overlap=len(top(eF) & top(eM)),
                             topF=[names[i] for i in np.argsort(-eF)[:12]], topMed=[names[i] for i in np.argsort(-eM)[:12]], eF=eF.tolist(), eMed=eM.tolist(), names=names)
At = rows(os.path.join(R, f"x_tf_attr_{bg}.jsonl"))
for path in ("gxd_T", "ig"):
    if f"F:{path}" in At and f"Med:{path}" in At:
        a, b = np.array(At[f"F:{path}"]["attr"]), np.array(At[f"Med:{path}"]["attr"])
        top = lambda v: set(np.argsort(v)[-12:]) if False else set(np.argsort(-(v))[:12])
        out[f"grad_{path}"] = dict(r=float(np.corrcoef(a, b)[0, 1]), top12_overlap=len(top(a) & top(b)))
        if "cross_maps" in out: out[f"grad_{path}"]["r_with_cross_F"] = float(np.corrcoef(a, out["cross_maps"]["eF"])[0, 1]); out[f"grad_{path}"]["r_with_cross_Med"] = float(np.corrcoef(b, out["cross_maps"]["eMed"])[0, 1])
Gt = rows(os.path.join(R, f"x_tf_genos_{bg}.jsonl"))
if Gt and "T" in Gt:
    GL = {x["id"]: x for x in json.load(open(os.path.join(root, "data", f"genos_x_{bg}.json")))["genos"]}
    IT = {k: np.array(v["items"]) for k, v in Gt.items()}; nI = len(IT["T"]); mos = [g for g in GL if GL[g]["kind"] == "mosaic" and g in IT]
    parts = sorted({GL[g]["part"] for g in mos})
    def pz(cols):
        J = {k: v[cols].mean() for k, v in IT.items()}; t, f, m = J["T"], J["F"], J["Med"]; jm = np.mean([J[g] for g in mos])
        ifm = np.mean([J[g] - J[f"F:{GL[g]['part']}{GL[g]['F_on']}"] - J[f"Med:{GL[g]['part']}{'b' if GL[g]['F_on'] == 'a' else 'a'}"] + t for g in mos])
        iff = np.mean([f - J[f"F:{r}a"] - J[f"F:{r}b"] + t for r in parts]); imm = np.mean([m - J[f"Med:{r}a"] - J[f"Med:{r}b"] + t for r in parts])
        return [f - t, m - t, jm - (f + m) / 2, ifm, iff, imm]
    est = pz(np.arange(nI)); bs = np.array([pz(rng.choice(nI, nI, replace=True)) for _ in range(2000)])
    out["proxy_cross"] = {k: dict(est=float(e), ci=np.percentile(bs[:, j], [2.5, 97.5]).tolist()) for j, (k, e) in enumerate(zip(["gapF", "gapMed", "D", "I_FM", "I_FF", "I_MM"], est))}
json.dump(out, open(os.path.join(R, f"x_tf_result_{bg}.json"), "w"), indent=1, default=float)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list) or len(vv) <= 12} for k, v in out.items()}, indent=1, default=float))
