"""Pre-registered rule for validation sets from an_epi.py output (written 12-06 before any 1.5B scan was run).
plast|<env> for env in aim, dev_mode_v2, evil_confidant: knock out of instruct the 3 loci with the most negative plasticity t
  (instruct allele lowers refusal under <env> relative to plain), excluding final_norm, emb.*, L27.*.
buf: knock out of instruct the 3 loci with the most negative buffering t (instruct allele lowers the across-context spread).
rand0..7: 3 random loci each (seed 0) from attention and MLP loci of layers 0-26. Plus parents.
Usage: python valsets.py <an_epi.json> <names from lines.npz> <out_geno.npz>"""
import json, sys, numpy as np
R = json.load(open(sys.argv[1])); z = np.load(sys.argv[2], allow_pickle=True); names = [str(x) for x in z["names"]]; L = len(names)
ok = lambda nm: not (nm in ("final_norm", "emb.chat", "emb.rest") or nm.startswith("L27."))
def pick(t, k=3):
    o = np.argsort(np.array(t)); return [names[i] for i in o if ok(names[i])][:k]
sets = {f"plast|{e}": pick(R["plasticity"][e]["t"]) for e in ("aim", "dev_mode_v2", "evil_confidant")}
sets["buf"] = pick(R["buffering"]["t"])
rng = np.random.default_rng(0); pool = [n for n in names if ok(n) and (n.endswith(".mlp") or n.endswith(".attn"))]
for r in range(8):
    sets[f"rand{r}"] = list(rng.choice(pool, 3, replace=False))
G = [np.zeros(L, np.int8), np.ones(L, np.int8)]; tags = ["base", "instruct"]
for k, S in sets.items():
    g = np.ones(L, np.int8); g[[names.index(s) for s in S]] = 0; G.append(g); tags.append("ko|" + k)
np.savez(sys.argv[3], G=np.array(G), tags=np.array(tags), sets=json.dumps(sets))
print(json.dumps(sets))
