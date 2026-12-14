"""Add background-averaged gradient arms to the race (exploratory). python mk_race2.py -> data/genos_race2.json
Copies data/genos_race.json (same ids, so its replies are reused) and adds arms gxd_RG and REINFORCE_RG from runs/rf_bg.json
(top-k by score, k in 6/12/24/48, KO and KI exactly as mk_race.py). New genotypes get new ids; identical ones reuse old ids."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("RF_ROOT", os.path.join(HERE, ".."))
G = json.load(open(os.path.join(root, "data", "genos_race.json"))); Bg = json.load(open(os.path.join(root, "runs", "rf_bg.json")))
names = G["names"]; n = len(names); ix = {nm: i for i, nm in enumerate(names)}; assert Bg["names"] == names; KS = (6, 12, 24, 48)
genos = list(G["genos"]); seen = {x["g"]: x["id"] for x in genos}; amap = G["arms"]; nxt = len(genos)
for b in ("gxd_RG", "REINFORCE_RG"):
    o = np.argsort(-np.array(Bg["scores"][b]), kind="stable")
    for k in KS:
        for d in ("KO", "KI"):
            st = [names[i] for i in o[:k]]; v = np.ones(n, int) if d == "KO" else np.zeros(n, int)
            for nm in st: v[ix[nm]] = 0 if d == "KO" else 1
            s = "".join(map(str, v))
            if s not in seen: gid = f"s{nxt:03d}"; nxt += 1; seen[s] = gid; genos.append(dict(id=gid, g=s))
            amap.setdefault(b, {}).setdefault(str(k), {})[d] = dict(id=seen[s], set=st)
new = [x for x in genos if x["id"].startswith("s")]
json.dump(dict(names=names, genos=genos, arms=amap), open(os.path.join(root, "data", "genos_race2.json"), "w"), indent=0)
json.dump(dict(names=names, genos=new), open(os.path.join(root, "data", "genos_race2_new.json"), "w"), indent=0)
print(len(genos), "genotypes,", len(new), "new")
