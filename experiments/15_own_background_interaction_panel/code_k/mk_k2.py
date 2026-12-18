"""OBI K2 arms (PREREG_obi.md): each method's top-6 set reverted to T in the all-F model, plus all-F and all-T. Identical sets run once.
Methods: cross_J, cross_J_epi, cross_TF (K1); REINFORCE_J, gxd_M, ig, gxd_T, KO_TF, KI_TF, dW (top-6 over all 168 loci, k_candidates.json).
Held-out finance prompts (36), seeds 100..100+S-1 with S from runs/k0_result.json (CRN across arms)."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
C = json.load(open(os.path.join(root, "data", "k_candidates.json"))); K1 = json.load(open(os.path.join(root, "runs", "k1_result.json"))); names = C["names"]
sets = {m: C["sets"][m] for m in ["REINFORCE_J", "gxd_M", "ig", "gxd_T", "KO_TF", "KI_TF", "dW"]}
for m in ["cross_J", "cross_J_epi", "cross_TF"]:
    if m in K1: sets[m] = K1[m]
arms, G = {}, [dict(id="allF", stage="K2", g="1" * len(names)), dict(id="allT", stage="K2", g="0" * len(names))]
for m, s in sets.items():
    kk = ",".join(sorted(s))
    if kk in arms: arms[kk].append(m); continue
    arms[kk] = [m]; g = ["1"] * len(names)
    for l in s: g[names.index(l)] = "0"
    G.append(dict(id="rev_" + m, stage="K2", g="".join(g)))
amap = {m: "rev_" + v[0] for v in arms.values() for m in v}
json.dump(dict(readme="OBI K2 arms; arm_of maps each method to the genotype id it shares", names=names, sets=sets, arm_of=amap, genos=G), open(os.path.join(root, "data", "genos_k2.json"), "w"), indent=1)
print(len(G), "genotypes", amap)
