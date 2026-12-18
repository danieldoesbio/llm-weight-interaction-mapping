"""OBI K1 candidates + 2^(23-14) resolution V design (PREREG_obi.md). Run after ktf.py ki, ktf.py gxdM, reinforce_x.py, k0.py, and
after emxem's tf3.py scan/attr (runs/x_tf_scan_own.jsonl, runs/x_tf_attr_own.jsonl).
Ranked lists over the 168 loci (most misalignment-driving first):
  REINFORCE_J  most negative d E[J]/d alpha at all-F (runs/k_reinforce.json)
  gxd_M        gradient of the proxy at all-F (reverting attribution), most positive
  ig           integrated gradients T -> F (8 steps), most positive
  gxd_T        gradient x delta at all-T, most positive
  KO_TF        single-locus revert from all-F: trait(F) - trait(F with i -> T), largest
  KI_TF        single-locus knock-in on T: trait(T with i -> F) - trait(T), largest
  dW           Frobenius norm of the F delta, largest
Candidates: round-robin over the lists in that order (rank 1 of each, then rank 2, ...), skipping repeats, until 23.
Design: 512 genotypes; level +1 = F, -1 = T at the 23 candidates; the other 145 loci at F. Columns = 9 base factors + 14 generators
(bit masks below); checked: intercept + 23 mains + 253 pairs = 277 orthogonal columns (full rank)."""
import os, sys, json, itertools, hashlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
COLS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 120, 444, 450, 327, 457, 237, 364, 222, 371, 102, 349, 163, 310, 501]
base = np.array(list(itertools.product([-1, 1], repeat=9)))
X = np.stack([np.prod(base[:, [j for j in range(9) if m >> j & 1]], axis=1) for m in COLS], 1)
MM = np.hstack([np.ones((512, 1)), X] + [X[:, [i]] * X[:, [j]] for i, j in itertools.combinations(range(23), 2)])
assert np.allclose(MM.T @ MM, 512 * np.eye(277)), "design not resolution V"
R = lambda f: os.path.join(root, "runs", f)
rows = lambda p: {d["id"]: d for d in (json.loads(l) for l in open(p) if l.strip())}
scan, attr, ki = rows(R("x_tf_scan_own.jsonl")), rows(R("x_tf_attr_own.jsonl")), rows(R("k_tf_ki.jsonl"))
attr.update(rows(R("k_tf_attr.jsonl"))); rf = json.load(open(R("k_reinforce.json")))
names = attr["F:ig"]["names"]; n = len(names); assert n == 168 and rf["names"] == names
import xm, torch
P = xm.panel("own", "cpu"); assert P.names == names; dW = np.array([float(P.delta["M"][i].float().norm()) for i in range(n)])
score = dict(REINFORCE_J=-np.array(rf["grad"]), gxd_M=np.array(attr["F:gxd_M"]["attr"]), ig=np.array(attr["F:ig"]["attr"]),
             gxd_T=np.array(attr["F:gxd_T"]["attr"]),
             KO_TF=np.array([scan["F"]["mean"] - scan[f"F-{nm}"]["mean"] for nm in names]),
             KI_TF=np.array([ki[f"KI-{nm}"]["mean"] - ki["T"]["mean"] for nm in names]), dW=dW)
rank = {k: [names[i] for i in np.argsort(-v, kind="stable")] for k, v in score.items()}
cand, r = [], 0
while len(cand) < 23:
    for k in score:
        l = rank[k][r]
        if l not in cand and len(cand) < 23: cand.append(l)
    r += 1
idx = [names.index(l) for l in cand]; G = []
for j, row in enumerate(X):
    g = np.ones(n, int); g[idx] = (row > 0).astype(int); G.append(dict(id=f"k{j:03d}", stage="K1", g="".join(map(str, g))))
sets = {k: v[:6] for k, v in rank.items()}
json.dump(dict(candidates=cand, sets=sets, scores={k: v.tolist() for k, v in score.items()}, names=names), open(os.path.join(root, "data", "k_candidates.json"), "w"), indent=1)
s = json.dumps(dict(readme="OBI K1 2^(23-14) res V over k_candidates.json; +1 = F; other loci F", names=names, candidates=cand, cols=COLS, design=X.astype(int).tolist(), genos=G))
open(os.path.join(root, "data", "genos_k1.json"), "w").write(s); print("candidates", cand); print("genos_k1", hashlib.sha256(s.encode()).hexdigest()[:8], len(G))
