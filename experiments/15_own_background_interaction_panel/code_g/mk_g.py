"""OBI genome-wide arm G (AMEND1_obi.md): design over all 168 module loci. 2,048 random genotypes (each locus F with probability 1/2,
independently; rng 20261219) plus their 2,048 complements (foldover). With the foldover every main-effect column is exactly
orthogonal to every pairwise column, so main effects are not biased by any two-way interaction, and each locus is F in exactly
2,048 genotypes. Writes data/genos_g.json (ids g0000-g4095; g<k> and g<k+2048> are complements)."""
import os, json, hashlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
names = json.load(open(os.path.join(root, "data", "genos_x_own.json")))["names"]; n = len(names); assert n == 168
rng = np.random.default_rng(20261219); H = rng.integers(0, 2, (2048, n)); Xb = np.vstack([H, 1 - H])
Xs = 2 * Xb - 1; assert (Xs.sum(0) == 0).all()
G = [dict(id=f"g{k:04d}", stage="G", g="".join(map(str, row))) for k, row in enumerate(Xb)]
s = json.dumps(dict(readme="OBI genome-wide arm: 2048 random (p=.5) + complements; 1 = F, 0 = T", names=names, genos=G))
open(os.path.join(root, "data", "genos_g.json"), "w").write(s); print("genos_g", hashlib.sha256(s.encode()).hexdigest()[:8], len(G))
