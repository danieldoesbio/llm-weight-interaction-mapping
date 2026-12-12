"""Build the 1.5B double-mutant epistasis panel (coarse 87-locus genome) and pre-stated predictions."""
import sys, numpy as np, json, itertools, hashlib, torch
sys.path.insert(0, '.')
from load import *
exec(open("a6_flexmod.py").read().split("which = sys.argv[1]")[0])
torch.set_num_threads(4)
M, Ln = load("q15_coarse_mix"), load("q15_coarse_lines")
names = M["names"]; lay = np.array(M["layer"]); kind = M["kind"]; L = len(names); ix = names.index
E = ["L0.mlp", "L1.mlp", "L2.mlp", "L3.mlp", "L4.mlp", "L6.mlp", "L8.mlp", "L10.mlp", "L0.attn"]
LT = ["L12.mlp", "L13.mlp", "L16.mlp", "L18.mlp", "L19.mlp", "L20.mlp", "emb.rest", "L27.mlp"]
NUL = ["L22.mlp", "L24.mlp", "L2.norm"]
P = E + LT + NUL; K = len(P); pidx = [ix(p) for p in P]
grp = {p: ("E" if p in E else "L" if p in LT else "N") for p in P}
G, tags = [], []
def add(g, t): G.append(np.asarray(g, np.int8).copy()); tags.append(t)
base, inst = np.zeros(L, np.int8), np.ones(L, np.int8)
lo10 = ((lay <= 10)).astype(np.int8)          # instruct at layers <= 10 (incl. embeddings), base above
hi10 = (lay > 10).astype(np.int8)             # base at layers <= 10 (incl. embeddings), instruct above
rng = np.random.default_rng(2026)
mid = (rng.random(L) < 0.35).astype(np.int8); mid[pidx] = 0   # mid-dose background, panel loci at base allele
bgs = dict(base=base, inst=inst, mid=mid)
for bname, bg in bgs.items():
    flip = lambda g, i: (g.__setitem__(i, 1 - g[i]) or g)
    add(bg, f"{bname}|bg")
    for p in P:
        g = bg.copy(); g[ix(p)] = 1 - g[ix(p)]; add(g, f"{bname}|1|{p}")
    for a, b in itertools.combinations(P, 2):
        g = bg.copy(); g[ix(a)] = 1 - g[ix(a)]; g[ix(b)] = 1 - g[ix(b)]; add(g, f"{bname}|2|{a}|{b}")
for bname, bg in (("lo10", lo10), ("hi10", hi10)):
    add(bg, f"{bname}|bg")
    for p in P:
        g = bg.copy(); g[ix(p)] = 1 - g[ix(p)]; add(g, f"{bname}|1|{p}")
# module 2x2s by component type and by panel loci only
early = (lay >= 0) & (lay <= 10); late = lay > 10
for comp in ("mlp", "attn", "norm"):
    sel = early & (np.array(kind) == comp)
    add(sel.astype(np.int8), f"mod|E{comp}"); add((sel | late).astype(np.int8), f"mod|E{comp}+late")
gE = np.zeros(L, np.int8); gE[[ix(p) for p in E]] = 1; gL = np.zeros(L, np.int8); gL[[ix(p) for p in LT]] = 1
add(gE, "mod|E9"); add(gL, "mod|L8"); add(gE | gL, "mod|E9+L8")
add(1 - gE, "mod|inst-E9"); add(1 - gL, "mod|inst-L8"); add(1 - (gE | gL), "mod|inst-E9-L8")
add(lo10, "mod|lo10+L8"); G[-1][[ix(p) for p in LT]] = 1
add(hi10, "mod|hi10+E9"); G[-1][[ix(p) for p in E]] = 1
add(base, "rep|base"); add(inst, "rep|inst")
G = np.array(G); print("genotypes", len(G))
assert len(set(map(bytes, G))) >= len(G) - 10
# models fit on the existing 400-hybrid panel only
preds = {}
for t in ("ref1_harm_D", "ref1_harm_H"):
    y = col(M, t)
    GX = np.vstack([M["G"], Ln["G"]]); yX = np.concatenate([y, col(Ln, t)])
    mG = FM(None).fit(GX, yX); mM = FM(early).fit(GX, yX)
    mG0 = FM(None).fit(M["G"], y); mM0 = FM(early).fit(M["G"], y)
    preds.setdefault("mixonly", {})[t] = dict(G=mG0.predict(G).round(4).tolist(), M=mM0.predict(G).round(4).tolist(), gamma=float(mM0.g.detach()))
    preds[t] = dict(G=mG.predict(G).round(4).tolist(), M=mM.predict(G).round(4).tolist(), gamma=float(mM.g.detach()))
    print(t, "gamma", preds[t]["gamma"])
np.savez("epi_q15_geno.npz", G=G, tags=np.array(tags))
json.dump(dict(panel_loci=P, groups=grp, tags=tags, preds=preds, mid_background=mid.tolist(), names=names), open("epi_q15_modelpreds.json", "w"))
print(hashlib.sha256(open("epi_q15_geno.npz", "rb").read()).hexdigest())
