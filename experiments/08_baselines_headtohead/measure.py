"""Measure every pre-registered genotype on HELD-OUT prompts (full battery incl. off-target traits). Resumable.
usage: python measure.py PREREG.json OUT.json"""
import sys, os, json, hashlib, time, numpy as np
from common import *
P = json.load(open(sys.argv[1])); outp = sys.argv[2]
org, loci = load(threads=int(os.environ.get("NT", 4))); nL = len(loci)
assert [l.name for l in loci] == P["names"]
bat = sc.Battery(org.tok, heldout=True, seed=1)
R = json.load(open(outp)) if os.path.exists(outp) else {"traits": bat.trait_names, "runs": {}}
def key(g): return hashlib.sha1(np.asarray(g, np.int8).tobytes()).hexdigest()[:16]
todo = [("base", np.zeros(nL, int)), ("instruct", np.ones(nL, int))]
def geno(S, side):
    g = np.zeros(nL, int) if side == "in" else np.ones(nL, int); g[np.array(S, int)] = 1 if side == "in" else 0; return g
for sk, s in P["sets"].items(): todo.append((sk, geno(s["loci"], s["side"])))
for nk, NS in P["nulls"].items():
    side = nk.split("|")[1]
    for r, S in enumerate(NS): todo.append((f"{nk}|null{r}", geno(S, side)))
for i, g in enumerate(P["hybrids"]["G"]): todo.append((f"hyb{i}", np.array(g)))
R.setdefault("label2key", {})
t0 = time.time(); n = 0
for lab, g in todo:
    k = key(g); R["label2key"][lab] = k
    if k in R["runs"]: continue
    org.express(g); R["runs"][k] = bat.traits(org.model).tolist(); n += 1
    if n % 10 == 0:
        json.dump(R, open(outp, "w")); print(n, len(todo), round(time.time() - t0), flush=True)
json.dump(R, open(outp, "w")); print("done", len(R["runs"]))
