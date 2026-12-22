"""IHX amendment 2: Falcon3-1B designed pair panel, built from the EXISTING Falcon single-swap map only (no new data).
Selection rule (stated in AMEND2_ihx.md before any Falcon panel data):
  score s_k = mean over harm D and harm H of |knock-in effect into base| (falcon_map.json singles ki) for module k;
  early = layers <= 6 (first 39% of 18 layers, matching Qwen's <= 10 of 28); candidates exclude emb.chat and final_norm.
  E = the 9 early attn/mlp/norm modules with largest s; L = the 8 modules with largest s among layers >= 7 plus emb.rest;
  N = the 3 modules with smallest s among the rest (layers any, not emb.*, not final_norm).
Genotypes mirror the Qwen epistasis panel: base, Instruct and a 35% mid background (rng 2026, panel modules at base),
each with 20 singles and 190 pairs; lo/hi depth cut (layers <= 6 incl. embeddings) backgrounds; the 2^3 E x L x rest cube."""
import json, itertools, hashlib, numpy as np
fm = json.load(open("/mnt/project-files/replication2/results/falcon_map.json")); names = fm["names"]; K = len(names)
lay = np.array([-1 if n.startswith("emb.") else 10**3 if n == "final_norm" else int(n.split(".")[0][1:]) for n in names])
nL = int(max(l for l in lay if l < 10**3)) + 1; lay[lay == 10**3] = nL
ki = np.array(fm["singles"]["ref_harm|D"]["ki"]), np.array(fm["singles"]["ref_harm|H"]["ki"]); s = (np.abs(ki[0]) + np.abs(ki[1])) / 2
EARLY = 6
cand = [k for k in range(K) if names[k] not in ("emb.chat", "final_norm")]
E = sorted([k for k in cand if 0 <= lay[k] <= EARLY], key=lambda k: -s[k])[:9]
L = sorted([k for k in cand if lay[k] > EARLY or names[k] == "emb.rest"], key=lambda k: -s[k])[:8]
N = sorted([k for k in cand if k not in E + L and names[k] != "emb.rest"], key=lambda k: s[k])[:3]
E, L, N = [sorted(x, key=lambda k: (lay[k], names[k])) for x in (E, L, N)]
P = [names[k] for k in E + L + N]; grp = {names[k]: g for g, ks in (("E", E), ("L", L), ("N", N)) for k in ks}
ix = names.index; pidx = [ix(p) for p in P]
G, tags = [], []
def add(g, t): G.append(np.asarray(g, np.int8).copy()); tags.append(t)
base, inst = np.zeros(K, np.int8), np.ones(K, np.int8)
lo = (lay <= EARLY).astype(np.int8); hi = 1 - lo
rng = np.random.default_rng(2026); mid = (rng.random(K) < 0.35).astype(np.int8); mid[pidx] = 0
for bname, bg in (("base", base), ("inst", inst), ("mid", mid)):
    add(bg, f"{bname}|bg")
    for p in P: g = bg.copy(); g[ix(p)] ^= 1; add(g, f"{bname}|1|{p}")
    for a, b in itertools.combinations(P, 2): g = bg.copy(); g[ix(a)] ^= 1; g[ix(b)] ^= 1; add(g, f"{bname}|2|{a}|{b}")
add(lo, "lo|bg"); add(hi, "hi|bg")
gE = np.zeros(K, np.int8); gE[[ix(names[k]) for k in E]] = 1; gL = np.zeros(K, np.int8); gL[[ix(names[k]) for k in L]] = 1
add(gE, "mod|E9"); add(gL, "mod|L8"); add(gE | gL, "mod|E9+L8"); add(1 - gE, "mod|inst-E9"); add(1 - gL, "mod|inst-L8"); add(1 - (gE | gL), "mod|inst-E9-L8")
add(base, "rep|base"); add(inst, "rep|inst")
G = np.array(G); print("genotypes", len(G)); print("E", [names[k] for k in E]); print("L", [names[k] for k in L]); print("N", [names[k] for k in N])
print("s E", np.round(s[E], 3), "L", np.round(s[L], 3), "N", np.round(s[N], 3))
json.dump(dict(model="Falcon3-1B Base x Instruct", names=names, layer=lay.tolist(), early_max_layer=EARLY, panel_loci=P, groups=grp,
               mid_background=mid.tolist(), lo=lo.tolist(), tags=tags, G=G.tolist(), score_s=s.tolist()), open("falcon_design.json", "w"))
print("sha256", hashlib.sha256(open("falcon_design.json", "rb").read()).hexdigest())
