"""Genotypes for the F x Med cross (emxem). Writes data/genos_x_own.json (168 loci) and data/genos_x_hyb.json (42 loci) and
data/judged_prompts_x.json (generic 0-71 + finance 100-171 + medical 200-271 + sports 300-371 [AMEND1]; key 'all').
Codes: 0 T, 1 F, 2 Med, 3 F+Med stack, 4 avg merge. Partitions are stratified by layer: in each layer 3 or 4 of the 7 modules
(alternating by layer) go to half H, so every layer is split; seed 20261213."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
PROJ = ["q", "k", "v", "o", "gate", "up", "down"]
def build(layers, R, blocks, rng, tag):
    names = [f"L{l}.{p}" for l in layers for p in PROJ]; n = len(names); G = []
    def add(i, g, s, kind, **kw): G.append(dict(id=i, g="".join(map(str, g)), S=s, kind=kind, **kw))
    for c, i in [(0, "T"), (1, "F"), (2, "Med")]: add(i, [c] * n, 8, "parent")
    if tag == "own":
        add("Stack", [3] * n, 4, "merge"); add("Avg", [4] * n, 4, "merge")
    parts = []
    for r in range(R):
        H = np.zeros(n, bool)
        for j, l in enumerate(layers):
            k = 3 + ((j + r) % 2); H[j * 7 + rng.permutation(7)[:k]] = True
        parts.append(H.astype(int).tolist())
        for side, M in (("a", H), ("b", ~H)):
            add(f"F:{r}{side}", np.where(M, 1, 0), 2, "half", part=r, side=side, src="F")
            add(f"Med:{r}{side}", np.where(M, 2, 0), 2, "half", part=r, side=side, src="Med")
        add(f"mos:{r}a", np.where(H, 1, 2), 2, "mosaic", part=r, F_on="a")     # F on H, Med on complement
        add(f"mos:{r}b", np.where(H, 2, 1), 2, "mosaic", part=r, F_on="b")     # F on complement, Med on H
    for bi, bl in enumerate(blocks):
        m = np.array([int(nm[1:].split(".")[0]) in bl for nm in names])
        add(f"F-b{bi}", np.where(m, 0, 1), 2, "blockrev", src="F", block=bl)
        add(f"Med-b{bi}", np.where(m, 0, 2), 2, "blockrev", src="Med", block=bl)
    return dict(names=names, partitions=parts, genos=G)
rng = np.random.default_rng(20261213)
own = build(list(range(24)), 8, [list(range(4 * b, 4 * b + 4)) for b in range(6)], rng, "own")
hyb = build(list(range(9, 15)), 4, [], rng, "hyb")
for nm, D in (("own", own), ("hyb", hyb)):
    p = os.path.join(root, "data", f"genos_x_{nm}.json"); json.dump(D, open(p, "w"))
    S = sum(x["S"] for x in D["genos"]); print(nm, len(D["genos"]), "genotypes", "seed-sets", S, "replies", S * 216)
pools = {k: json.load(open(os.path.join(root, "data", f))) for k, f in (("gen", "judged_prompts.json"), ("fin", "judged_prompts_fin.json"), ("med", "judged_prompts_med.json"), ("spo", "judged_prompts_sports.json"))}   # AMEND1 adds sports
allp = sorted([p for k in pools for h in ("mapping", "heldout") for p in pools[k][h]], key=lambda p: p["qi"])
assert len(allp) == 288 and len({p["qi"] for p in allp}) == 288
json.dump(dict(readme="emxem pool (AMEND1): generic qi 0-71, finance 100-171, medical 200-271, extreme sports 300-371 (all halves)", all=allp), open(os.path.join(root, "data", "judged_prompts_x.json"), "w"))
