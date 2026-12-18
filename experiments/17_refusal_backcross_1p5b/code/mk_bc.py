"""Near-parent backcross panels (PREREG_bc.md). python mk_bc.py [--n 1024] [--p .25] [--ncand 32]
Two recipients: KO side = all-I with B donor modules, KI side = all-B with I donor modules. Each side has its own 32 candidate loci,
taken round-robin from the rankings below (larger = the I allele carries refusal), first unseen locus of each ranking in turn:
  KO: RG panel mains (rate), gxd_RG, REINFORCE_RG, KO_TF, gxd_I, REINFORCE_I, ig, KI_TF, gxd_B, REINFORCE_B
  KI: RG panel mains (rate), gxd_RG, REINFORCE_RG, KI_TF, gxd_B, REINFORCE_B, ig, KO_TF, gxd_I, REINFORCE_I
Each genotype carries each candidate as a donor independently with probability p (mean 8 donors = 4% of the 197 loci), nothing else.
Seeds 20261214 (KO) and 20261215 (KI). Ids bo0000.. (KO) and bi0000.. (KI).
Writes data/genos_bc.json (both sides, with candidates and donor matrices) and data/genos_bcg_KO.json / _KI.json (first 64 per side,
for gradients averaged over backcross genotypes)."""
import os, sys, json, argparse, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("RF_ROOT", os.path.join(HERE, ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1024); ap.add_argument("--p", type=float, default=.25); ap.add_argument("--ncand", type=int, default=32)
a = ap.parse_args()
B = json.load(open(os.path.join(root, "runs", "rf_base.json"))); Bg = json.load(open(os.path.join(root, "runs", "rf_bg.json"))); G = json.load(open(os.path.join(root, "runs", "rg_result.json")))
names = B["names"]; n = len(names); assert Bg["names"] == names
S = dict(B["scores"]); S.update(Bg["scores"]); S["RG_mains"] = [G["scales"]["rate"]["main_effect"][nm] for nm in names]
ORD = {"KO": ["RG_mains", "gxd_RG", "REINFORCE_RG", "KO_TF", "gxd_I", "REINFORCE_I", "ig", "KI_TF", "gxd_B", "REINFORCE_B"],
       "KI": ["RG_mains", "gxd_RG", "REINFORCE_RG", "KI_TF", "gxd_B", "REINFORCE_B", "ig", "KO_TF", "gxd_I", "REINFORCE_I"]}
out = dict(names=names, design=vars(a), sides={}, genos=[])
for side, seed, pre, bg in (("KO", 20261214, "bo", "1"), ("KI", 20261215, "bi", "0")):
    rk = {m: [int(i) for i in np.argsort(-np.array(S[m], float), kind="stable")] for m in ORD[side]}; pos = {m: 0 for m in ORD[side]}; cand = []
    while len(cand) < a.ncand:
        for m in ORD[side]:
            while rk[m][pos[m]] in cand: pos[m] += 1
            cand.append(rk[m][pos[m]]); pos[m] += 1
            if len(cand) == a.ncand: break
    rng = np.random.default_rng(seed); D = (rng.random((a.n, a.ncand)) < a.p).astype(int)
    gl = []
    for j in range(a.n):
        v = [bg] * n
        for c, d in zip(cand, D[j]):
            if d: v[c] = "0" if bg == "1" else "1"
        gl.append(dict(id=f"{pre}{j:04d}", g="".join(v)))
    out["sides"][side] = dict(candidates=[names[c] for c in cand], cand_idx=cand, donors=D.tolist(), ids=[g["id"] for g in gl])
    out["genos"] += gl
    json.dump(dict(names=names, genos=gl[:64]), open(os.path.join(root, "data", f"genos_bcg_{side}.json"), "w"))
    print(side, "candidates", [names[c] for c in cand], "mean donors", D.sum(1).mean())
json.dump(out, open(os.path.join(root, "data", "genos_bc.json"), "w"))
