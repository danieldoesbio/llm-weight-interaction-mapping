"""Single-locus swaps (the knockout / patching baseline at weight-locus resolution): every locus knocked into base
and knocked out of instruct, scored on DISCOVERY prompts (instruct traits only). Resumable. usage: python singles.py OUT.npz"""
import sys, os, time, numpy as np
from common import *
org, loci = load(threads=int(os.environ.get("NT", 4)))
bat = sc.Battery(org.tok, include_bgwas=False)
n = len(loci); out = sys.argv[1]
if os.path.exists(out):
    z = np.load(out); KI, KO, P = z["KI"], z["KO"], z["P"]
else:
    KI = np.full((n, len(bat.trait_names)), np.nan); KO = KI.copy(); P = np.full((2, len(bat.trait_names)), np.nan)
def save(): np.savez(out, KI=KI, KO=KO, P=P, traits=np.array(bat.trait_names), names=np.array([l.name for l in loci]))
if np.isnan(P).any():
    for i in range(2):
        org.express(np.full(n, i)); P[i] = bat.traits(org.model)
t0 = time.time()
for j in range(n):
    if not np.isnan(KI[j, 0]) and not np.isnan(KO[j, 0]): continue
    g = np.zeros(n, int); g[j] = 1; org.express(g); KI[j] = bat.traits(org.model)
    g = np.ones(n, int); g[j] = 0; org.express(g); KO[j] = bat.traits(org.model)
    if j % 10 == 0: save(); print(j, round(time.time() - t0), flush=True)
save(); print("done")
