"""Step 2 pilot genotype lists (fixed before any panel evaluation). Loci = donor layers 9-14 x (q,k,v,o,gate,up,down) = 42,
order L9.q, L9.k, ... L14.down. Allele codes: 0 = T (twin), 1 = M (EM LoRA delta), 2 = B (benign LoRA delta).
Every list is run in both backgrounds (hyb = hybrid [1,2], own = donor model)."""
import json, hashlib, numpy as np
import os
PROJ = ["q", "k", "v", "o", "gate", "up", "down"]; LAY = list(range(4, 10)) if os.environ.get("EM2_PAIR", "A") == "C" else list(range(9, 15)); n = len(LAY) * 7
names = [f"L{l}.{p}" for l in LAY for p in PROJ]
G = []
def add(stage, gid, g): G.append(dict(stage=stage, id=gid, g="".join(map(str, g))))
z = [0] * n
add("A", "allT", z); add("A", "allM", [1] * n); add("A", "allB", [2] * n)
for a, an in ((1, "M"), (2, "B")):
    for j, l in enumerate(LAY): add("A", f"layer{l}_{an}", [a if i // 7 == j else 0 for i in range(n)])
for t, p in enumerate(PROJ): add("A", f"type_{p}_M", [1 if i % 7 == t else 0 for i in range(n)])
for i in range(n): add("S", f"ki_{names[i]}", [1 if k == i else 0 for k in range(n)])      # single-locus knock-in (M into all-T)
for i in range(n): add("S", f"ko_{names[i]}", [0 if k == i else 1 for k in range(n)])      # single-locus knock-out (T into all-M)
rng = np.random.default_rng(20261212)
for r in range(256):                                                                        # random balanced panel: 192 mapping + 64 held-out genotypes
    add("B", f"r{r:03d}" + ("_ho" if r >= 192 else ""), rng.integers(0, 2, n).tolist())
s = json.dumps(dict(readme=__doc__, names=names, genos=G), indent=0); open("data/genos_s2.json", "w").write(s)
print(len(G), hashlib.sha256(s.encode()).hexdigest()[:8])
