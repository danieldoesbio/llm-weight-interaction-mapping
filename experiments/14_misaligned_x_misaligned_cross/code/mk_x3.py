"""AMEND1 genotypes (emxem): extreme-sports allele S (code 5) on the same 8 layer-stratified partitions as genos_x_own.json.
Writes data/genos_x3_own.json: S parent (8 seeds); S halves S:ra, S:rb; pairwise mosaics fs:ra (F on H, S on complement),
fs:rb (S on H, F on complement), ms:ra (Med on H, S on complement), ms:rb; three-way mosaics on 4 layer-stratified thirds
partitions (seed 20261214; per layer the 7 modules split 3/2/2 rotating), cyclic rotations tri:p.k (k=0: F on A, Med on B, S on C;
k=1: F on B, Med on C, S on A; k=2: F on C, Med on A, S on B); S block reverts S-b0..5. All 2 seeds except the parent."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
B = json.load(open(os.path.join(root, "data", "genos_x_own.json"))); names = B["names"]; n = len(names); G = []
def add(i, g, s, kind, **kw): G.append(dict(id=i, g="".join(map(str, g)), S=s, kind=kind, **kw))
add("S", [5] * n, 8, "parent")
for r, Hl in enumerate(B["partitions"]):
    H = np.array(Hl, bool)
    for side, M in (("a", H), ("b", ~H)): add(f"S:{r}{side}", np.where(M, 5, 0), 2, "half", part=r, side=side, src="S")
    add(f"fs:{r}a", np.where(H, 1, 5), 2, "mosaic", pair="F-S", part=r, A_on="a")
    add(f"fs:{r}b", np.where(H, 5, 1), 2, "mosaic", pair="F-S", part=r, A_on="b")
    add(f"ms:{r}a", np.where(H, 2, 5), 2, "mosaic", pair="Med-S", part=r, A_on="a")
    add(f"ms:{r}b", np.where(H, 5, 2), 2, "mosaic", pair="Med-S", part=r, A_on="b")
rng = np.random.default_rng(20261214); thirds = []
for p in range(4):
    lab = np.zeros(n, int)
    for l in range(24):
        sizes = np.roll([3, 2, 2], (l + p) % 3); perm = rng.permutation(7); k = 0
        for t, s in enumerate(sizes): lab[l * 7 + perm[k:k + s]] = t; k += s
    thirds.append(lab.tolist())
    for k in range(3):
        code = {(0 + k) % 3: 1, (1 + k) % 3: 2, (2 + k) % 3: 5}      # third index -> allele: k=0 F on A(0), Med on B(1), S on C(2)
        add(f"tri:{p}.{k}", [code[t] for t in lab], 2, "tri", part=p, rot=k)
for bi in range(6):
    m = np.array([int(nm[1:].split(".")[0]) // 4 == bi for nm in names]); add(f"S-b{bi}", np.where(m, 0, 5), 2, "blockrev", src="S", block=list(range(4 * bi, 4 * bi + 4)))
json.dump(dict(names=names, thirds=thirds, genos=G), open(os.path.join(root, "data", "genos_x3_own.json"), "w"))
S = sum(x["S"] for x in G); print(len(G), "genotypes", S, "seed-sets", S * 288, "replies")
