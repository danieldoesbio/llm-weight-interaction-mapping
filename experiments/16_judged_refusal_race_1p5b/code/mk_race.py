"""Race genotypes (PREREG_rf.md). python mk_race.py -> data/genos_race.json
Arms: the 8 baselines in runs/rf_base.json (top-k by score) and the 3 cross arms in runs/rg_result.json; k in {6, 12, 24, 48};
KO: all-I with the arm's k loci set to B; KI: all-B with the arm's k loci set to I. Identical genotypes are sampled once.
Also all-I and all-B."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("RF_ROOT", os.path.join(HERE, ".."))
Bs = json.load(open(os.path.join(root, "runs", "rf_base.json"))); G = json.load(open(os.path.join(root, "runs", "rg_result.json")))
names = Bs["names"]; n = len(names); ix = {nm: i for i, nm in enumerate(names)}; KS = (6, 12, 24, 48)
BASE = ["REINFORCE_I", "REINFORCE_B", "gxd_I", "gxd_B", "ig", "KO_TF", "KI_TF", "dW"]; CROSS = ["cross_GW", "cross_epi", "cross_epi_logit"]
arms = {}
for b in BASE:
    o = np.argsort(-np.array(Bs["scores"][b]), kind="stable"); arms[b] = {str(k): {d: [names[i] for i in o[:k]] for d in ("KO", "KI")} for k in KS}
for c in CROSS: arms[c] = G["cross_sets"][c]
genos, seen, amap = [dict(id="allI", g="1" * n), dict(id="allB", g="0" * n)], {"1" * n: "allI", "0" * n: "allB"}, {}
for a, byk in arms.items():
    for k in map(str, KS):
        for d in ("KO", "KI"):
            v = np.ones(n, int) if d == "KO" else np.zeros(n, int)
            for nm in byk[k][d]: v[ix[nm]] = 0 if d == "KO" else 1
            s = "".join(map(str, v))
            if s not in seen: gid = f"r{len(genos):03d}"; seen[s] = gid; genos.append(dict(id=gid, g=s))
            amap.setdefault(a, {}).setdefault(k, {})[d] = dict(id=seen[s], set=byk[k][d])
json.dump(dict(names=names, genos=genos, arms=amap), open(os.path.join(root, "data", "genos_race.json"), "w"), indent=0)
print(len(genos), "race genotypes")
