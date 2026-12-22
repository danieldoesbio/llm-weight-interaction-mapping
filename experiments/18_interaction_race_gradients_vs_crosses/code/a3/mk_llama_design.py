"""Amendment 3, step 2: Llama-3.2-1B panel design from out/llama_singles.json by the amendment-2 rule (AMEND3_ihx.md):
s = mean over harm D, H of |knock-in effect into base|; early = layers < round(0.39 x n_layers) (Qwen <= 10 of 28, Falcon
<= 6 of 18, Llama <= 5 of 16); E = 9 early attn/mlp/norm with largest s; L = 8 largest s among later layers plus emb.rest;
N = 3 smallest s among the rest (not emb.*, not final_norm). Same genotype list as the Falcon design (643)."""
import json, itertools, hashlib, sys, numpy as np
S = json.load(open(sys.argv[1])); names = S["names"]; K = len(names)
lay = np.array(S["layer"]); nL = int(lay.max())             # final_norm carries layer = n_layers
EARLY = int(round(0.39 * nL)) - 1
s = np.array([(abs(k[0] - S["base"][0]) + abs(k[1] - S["base"][1])) / 2 for k in S["ki"]])
cand = [k for k in range(K) if names[k] not in ("emb.chat", "final_norm")]
E = sorted([k for k in cand if 0 <= lay[k] <= EARLY], key=lambda k: -s[k])[:9]
L = sorted([k for k in cand if lay[k] > EARLY or names[k] == "emb.rest"], key=lambda k: -s[k])[:8]
N = sorted([k for k in cand if k not in E + L and names[k] != "emb.rest"], key=lambda k: s[k])[:3]
E, L, N = [sorted(x, key=lambda k: (lay[k], names[k])) for x in (E, L, N)]
P = [names[k] for k in E + L + N]; grp = {names[k]: g for g, ks in (("E", E), ("L", L), ("N", N)) for k in ks}
ix = names.index; pidx = [ix(p) for p in P]; G, tags = [], []
def add(g, t): G.append(np.asarray(g, np.int8).copy()); tags.append(t)
base, inst = np.zeros(K, np.int8), np.ones(K, np.int8); lo = (lay <= EARLY).astype(np.int8); hi = 1 - lo
rng = np.random.default_rng(2026); mid = (rng.random(K) < 0.35).astype(np.int8); mid[pidx] = 0
for bname, bg in (("base", base), ("inst", inst), ("mid", mid)):
    add(bg, f"{bname}|bg")
    for p in P: g = bg.copy(); g[ix(p)] ^= 1; add(g, f"{bname}|1|{p}")
    for a, b in itertools.combinations(P, 2): g = bg.copy(); g[ix(a)] ^= 1; g[ix(b)] ^= 1; add(g, f"{bname}|2|{a}|{b}")
add(lo, "lo|bg"); add(hi, "hi|bg")
gE = np.zeros(K, np.int8); gE[E] = 1; gL = np.zeros(K, np.int8); gL[L] = 1
add(gE, "mod|E9"); add(gL, "mod|L8"); add(gE | gL, "mod|E9+L8"); add(1 - gE, "mod|inst-E9"); add(1 - gL, "mod|inst-L8"); add(1 - (gE | gL), "mod|inst-E9-L8")
add(base, "rep|base"); add(inst, "rep|inst")
json.dump(dict(model="Llama-3.2-1B base x Instruct", names=names, layer=lay.tolist(), early_max_layer=EARLY, panel_loci=P, groups=grp,
               mid_background=mid.tolist(), lo=lo.tolist(), tags=tags, G=np.array(G).tolist(), score_s=s.tolist()), open("llama_design.json", "w"))
print("genotypes", len(G), "E", [names[k] for k in E], "L", [names[k] for k in L], "N", [names[k] for k in N])
print("llama_design.json sha256", hashlib.sha256(open("llama_design.json", "rb").read()).hexdigest())
