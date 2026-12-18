"""RF genotype files (PREREG_rf.md). python mk_r.py r0 | g N
r0: allI, allB, and the early x late 2x2 with rest = I: II = allI, IB (early I, late B), BI, BB_restI.
g:  N/2 random genotypes over all 197 loci (each locus I with p = .5, seed 20261213) + their complements (foldover: mains orthogonal
    to every pair term). Ids g0000.. ; the complement of g{j} is g{j + N/2}."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from rf import PROJ, SHORT, EARLY_MAX, ROOT
L = 28; loci = [(l, p) for l in range(L) for p in PROJ]; names = [f"L{l}.{SHORT[p]}" for l, p in loci] + ["rest"]; n = len(names)
early = np.array([l <= EARLY_MAX for l, _ in loci] + [False]); late = np.array([l > EARLY_MAX for l, _ in loci] + [False])
s = lambda v: "".join(str(int(x)) for x in v)
out = os.path.join(ROOT, "data")
if sys.argv[1] == "r0":
    G = [("allI", np.ones(n)), ("allB", np.zeros(n))]
    for nm, e, lt in (("IB", 1, 0), ("BI", 0, 1), ("BB_restI", 0, 0)):
        v = np.zeros(n); v[early] = e; v[late] = lt; v[-1] = 1; G.append((nm, v))
    json.dump(dict(names=names, genos=[dict(id=i, g=s(v)) for i, v in G]), open(os.path.join(out, "genos_r0.json"), "w"))
elif sys.argv[1] == "g":
    N = int(sys.argv[2]); rng = np.random.default_rng(20261213); H = rng.integers(0, 2, (N // 2, n))
    X = np.vstack([H, 1 - H]); G = [dict(id=f"g{j:04d}", g=s(v)) for j, v in enumerate(X)]
    json.dump(dict(names=names, genos=G, design=f"{N // 2} random p=.5 + complements, seed 20261213"), open(os.path.join(out, "genos_rg.json"), "w"))
print("ok", sys.argv[1:])
