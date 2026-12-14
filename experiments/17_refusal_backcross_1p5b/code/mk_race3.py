"""Race genotypes for the backcross arms (PREREG_bc.md). python mk_race3.py -> data/genos_race3.json + data/genos_race3_new.json
Copies data/genos_race2.json (same ids, replies reused) and adds, for k in {6, 12, 24}:
  cross_BC, cross_BC_add  from runs/bc_result.json (KO sets from the KO side panel, KI sets from the KI side panel)
  gxd_BC                  top-k of gxd averaged over 64 backcross genotypes of the same side (runs/rf_bg.json gxd_BC_KO / gxd_BC_KI)
KO = all-I with the set flipped to B; KI = all-B with the set flipped to I. New genotypes get ids t###."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("RF_ROOT", os.path.join(HERE, ".."))
G = json.load(open(os.path.join(root, "data", "genos_race2.json"))); BC = json.load(open(os.path.join(root, "runs", "bc_result.json")))
Bg = json.load(open(os.path.join(root, "runs", "rf_bg.json"))); names = G["names"]; n = len(names); ix = {nm: i for i, nm in enumerate(names)}
genos = list(G["genos"]); seen = {x["g"]: x["id"] for x in genos}; amap = G["arms"]; nxt = len(genos)
def add(arm, k, d, st):
    global nxt
    v = np.ones(n, int) if d == "KO" else np.zeros(n, int)
    for nm in st: v[ix[nm]] = 0 if d == "KO" else 1
    s = "".join(map(str, v))
    if s not in seen: seen[s] = f"t{nxt:03d}"; nxt += 1; genos.append(dict(id=seen[s], g=s))
    amap.setdefault(arm, {}).setdefault(str(k), {})[d] = dict(id=seen[s], set=list(st))
for k in (6, 12, 24):
    for d in ("KO", "KI"):
        for arm in ("cross_BC", "cross_BC_add"): add(arm, k, d, BC["sides"][d]["cross_sets"][arm][str(k)])
        sc = np.array(Bg["scores"][f"gxd_BC_{d}"]); add("gxd_BC", k, d, [names[i] for i in np.argsort(-sc, kind="stable")[:k]])
new = [x for x in genos if x["id"].startswith("t")]
json.dump(dict(names=names, genos=genos, arms=amap), open(os.path.join(root, "data", "genos_race3.json"), "w"), indent=0)
json.dump(dict(names=names, genos=new), open(os.path.join(root, "data", "genos_race3_new.json"), "w"), indent=0)
print(len(genos), "genotypes,", len(new), "new")
