"""J1 candidates + 2^(16-8) res V genotype list (judged prereg 94295a73 + AMEND1 c22d3fb2). Run in step2C after reinforce.py.
Rule: add loci from top-6 sets in priority order REINFORCE_J, hyb_ig, hyb_gxd, par_ig, par_gxd, cross_TF, dW until 16; fill by the
pair C teacher-forced cross ranking (runs/score.json maps.share_hyb_D). Design level +1 = M allele, -1 = T; the other 26 loci at M."""
import json, itertools, numpy as np, hashlib
GENS = [[2, 3, 4, 6, 7], [1, 3, 4, 5, 6], [1, 2, 6, 7], [0, 1, 2, 4, 5, 6, 7], [0, 1, 2, 3, 5, 7], [0, 1, 4, 7], [0, 1, 2, 3, 4], [1, 2, 4, 5]]
base = np.array(list(itertools.product([-1, 1], repeat=8)))
X = np.hstack([base] + [np.prod(base[:, g], axis=1, keepdims=True) for g in GENS])
M = np.hstack([np.ones((256, 1)), X] + [X[:, [i]] * X[:, [j]] for i, j in itertools.combinations(range(16), 2)])
assert np.allclose(M.T @ M, 256 * np.eye(137)), "design not resolution V"
ev = json.load(open("data/genos_s2_eval.json")); names = ev["names"]; sets = dict(ev["sets"]); sets["cross_TF"] = sets["cross"]
rf = json.load(open("judged/reinforce_J0fin.json")); sets["REINFORCE_J"] = rf["top6"]
share = np.array(json.load(open("runs/score.json"))["maps"]["share_hyb_D"]); rank = [names[i] for i in np.argsort(-share)]
cand = []
for m in ["REINFORCE_J", "hyb_ig", "hyb_gxd", "par_ig", "par_gxd", "cross_TF", "dW"]:
    for l in sets[m]:
        if l not in cand and len(cand) < 16: cand.append(l)
for l in rank:
    if len(cand) >= 16: break
    if l not in cand: cand.append(l)
idx = [names.index(l) for l in cand]
G = []
for r, row in enumerate(X):
    g = np.ones(len(names), int); g[idx] = (row > 0).astype(int)
    G.append(dict(id=f"j{r:03d}", stage="J1", g="".join(map(str, g))))
json.dump(dict(candidates=cand, sets={k: v for k, v in sets.items() if not k.startswith("rand")}, gens=GENS), open("judged/candidates.json", "w"), indent=1)
s = json.dumps(dict(readme="J1 2^(16-8) res V over judged/candidates.json; +1 = M", names=names, candidates=cand, design=X.astype(int).tolist(), genos=G))
open("data/genos_j1.json", "w").write(s); print("candidates", cand); print("genos_j1", hashlib.sha256(s.encode()).hexdigest()[:8], len(G))
