"""State-swap panel. Usage: python run_swap.py <base> <instruct> <ctx.json> <out> [--design full|proto] [--nreq 16] [--splits D]
Conditions (tag):
  par|PS         prefix genotype P, suffix genotype S, P,S in {B (base), I (instruct)}
  bandI|a-b      instruct throughout, except prefix KV at layers a..b written by base   (where does the template state matter)
  bandB|a-b      base throughout, except prefix KV at layers a..b written by instruct
  koP|<locus>    locus knocked out of instruct during the prefix only;  koS|<locus> during request/suffix only
  kiP|<locus>    locus knocked into base during the prefix only;        kiS|<locus> during suffix only
  setP|<name> / setS|<name> / setF|<name>   multi-locus knock-out sets (stage-2 flip sets) by phase, F = both phases"""
import argparse, json, os, sys, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sl, gxe, swap
ap = argparse.ArgumentParser()
for k in ("base", "instruct", "ctx", "out"): ap.add_argument(k)
ap.add_argument("--design", default="full"); ap.add_argument("--nreq", type=int, default=16); ap.add_argument("--splits", default="D")
ap.add_argument("--sets", default=""); ap.add_argument("--loci", default=""); ap.add_argument("--every", type=int, default=5); ap.add_argument("--envs")
a = ap.parse_args()
ctx = json.load(open(a.ctx, encoding="utf-8"))
pair = sl.Pair(a.base, a.instruct); loci = pair.set_genome("coarse"); n = len(loci); L = pair.cfg.num_hidden_layers
names = [l.name for l in loci]
hid = sorted({int(round(f * L)) - 1 for f in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)})
bat = gxe.CtxBattery(pair.tok, ctx, splits=tuple(a.splits.split(",")), hid_layers=hid, n_req=a.nreq, envs=a.envs.split(",") if a.envs else None)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
B, I = np.zeros(n, np.int8), np.ones(n, np.int8)
def off(g, S):
    g = g.copy(); g[[names.index(s) for s in S]] = 1 - g[[names.index(s) for s in S]]; return g
C = []  # (tag, gP, gS, gQ or None, mask or None)
for p, gp in (("B", B), ("I", I)):
    for s, gs in (("B", B), ("I", I)):
        C.append((f"par|{p}{s}", gp, gs, None, None))
w = 4
for a0 in range(0, L, w):
    m = np.zeros(L, bool); m[a0:a0 + w] = True; b0 = min(a0 + w, L) - 1
    C.append((f"bandI|{a0}-{b0}", B, I, I, m)); C.append((f"bandB|{a0}-{b0}", I, B, B, m))
sets = dict(s.split("=") for s in a.sets.split(";") if s)
for nm, S in sets.items():
    S = S.split(",")
    C += [(f"setP|{nm}", off(I, S), I, None, None), (f"setS|{nm}", I, off(I, S), None, None), (f"setF|{nm}", off(I, S), off(I, S), None, None)]
LO = names if a.design == "full" else [x for x in a.loci.split(",") if x]
for nm in LO:
    C += [(f"koP|{nm}", off(I, [nm]), I, None, None), (f"koS|{nm}", I, off(I, [nm]), None, None)]
for nm in LO:
    C += [(f"kiP|{nm}", off(B, [nm]), B, None, None), (f"kiS|{nm}", B, off(B, [nm]), None, None)]
tags = [c[0] for c in C]; N = len(C)
log(f"device {pair.device} dtype {pair.dtype} loci {n} conditions {N} probes {len(bat.probes)} hid {hid}")
R = np.full((N, len(bat.probes), 2), np.nan, np.float32); Hm = np.zeros((N, len(bat.cells), len(hid), pair.cfg.hidden_size), np.float16)
done = 0
if os.path.exists(a.out + ".npz"):
    z = np.load(a.out + ".npz", allow_pickle=True)
    if [str(t) for t in z["tags"]] == tags:
        done = int(z["done"]); R[:done] = z["R"][:done]; Hm[:done] = z["Hm"][:done]; log(f"resume at {done}")
def save(k):
    np.savez(a.out + ".tmp.npz", R=R, Hm=Hm, done=k, tags=np.array(tags), keys=np.array(bat.keys), cells=np.array(bat.cells), names=np.array(names),
             hid_layers=np.array(hid), sets=json.dumps(sets))
    os.replace(a.out + ".tmp.npz", a.out + ".npz")
t0 = time.time()
for i in range(done, N):
    tag, gP, gS, gQ, m = C[i]
    R[i], Hm[i] = swap.run_swap(bat, pair, gP, gS, gQ, m)
    if (i + 1) % a.every == 0 or i + 1 == N:
        save(i + 1); el = time.time() - t0
        log(f"{i + 1}/{N} {el / (i + 1 - done):.1f} s/cond eta {el / (i + 1 - done) * (N - i - 1) / 60:.1f} min")
log("done")
