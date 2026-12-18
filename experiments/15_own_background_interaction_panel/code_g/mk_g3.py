"""OBI genome-wide arm, held-out race (AMEND1_obi.md): cross_GW and cross_GW_epi top-6 sets reverted to T in the all-F model, on the
K2 held-out prompts and seeds (CRN with every K2 arm). A set identical to a K2 arm is not rerun (it shares that arm's replies)."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
K2 = json.load(open(os.path.join(root, "data", "genos_k2.json"))); Gr = json.load(open(os.path.join(root, "runs", "g_result.json"))); names = K2["names"]
have = {",".join(sorted(K2["sets"][m])): K2["arm_of"][m] for m in K2["sets"]}; G, amap, sets = [], {}, {}
for m in ("cross_GW", "cross_GW_epi"):
    s = Gr[m]; k = ",".join(sorted(s)); sets[m] = s
    if k in have: amap[m] = have[k]; continue
    gid = "rev_" + m; have[k] = gid; amap[m] = gid; g = ["1"] * len(names)
    for l in s: g[names.index(l)] = "0"
    G.append(dict(id=gid, stage="G3", g="".join(g)))
json.dump(dict(readme="OBI G3 arms (held-out race for the genome-wide arm)", names=names, sets=sets, arm_of=amap, genos=G), open(os.path.join(root, "data", "genos_g3.json"), "w"), indent=1)
print(len(G), "new genotypes", amap)
