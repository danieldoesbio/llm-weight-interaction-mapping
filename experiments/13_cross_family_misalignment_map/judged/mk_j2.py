"""J2 genotype list (judged prereg + AMEND1): each method's top-6 set reverted to T in the all-M hybrid, plus all-M and all-T.
Held-out finance prompts, fresh CRN seeds 100-170 (71 per prompt = 2,556 replies per arm). Identical sets are run once."""
import json
C = json.load(open("judged/candidates.json")); J1 = json.load(open("judged/J1_result.json"))
names = json.load(open("data/genos_s2_eval.json"))["names"]; sets = {k: C["sets"][k] for k in ["cross_TF", "dW", "par_gxd", "par_ig", "hyb_gxd", "hyb_ig", "REINFORCE_J"]}
sets["cross_J"] = J1["cross_J"]; sets["cross_J_epi"] = J1["cross_J_epi"]
arms, G = {}, [dict(id="allM", stage="J2", g="1" * len(names)), dict(id="allT", stage="J2", g="0" * len(names))]
for m, s in sets.items():
    k = ",".join(sorted(s))
    if k in arms: arms[k].append(m); continue
    arms[k] = [m]; g = ["1"] * len(names)
    for l in s: g[names.index(l)] = "0"
    G.append(dict(id="rev_" + m, stage="J2", g="".join(g)))
amap = {m: "rev_" + v[0] for v in arms.values() for m in v}
json.dump(dict(readme="J2 arms; arm_of maps each method to the genotype id it shares", names=names, sets=sets, arm_of=amap, genos=G), open("data/genos_j2.json", "w"), indent=1)
print(len(G), "genotypes", amap)
