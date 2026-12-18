"""IHX amendment 1 (AMEND1_ihx.md): Gauss-Kronrod 17-point check of the 8-node quadrature.
Computes only the 9 Kronrod nodes not already in the 8-node Gauss-Legendre rule:
  gk_base_k: a = u_k * delta_P (base local path), columns: 20 panel e_j
  gk_glob_k: a = u_k * 1 (global path), columns: d_E, d_L, ones, d_lo (block terms)
Resumable; same engine, h and settings as run_ihx.py; writes into the same out dir."""
import argparse, json, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ihx import Engine
ap = argparse.ArgumentParser()
ap.add_argument("--mb", required=True); ap.add_argument("--mi", required=True); ap.add_argument("--items", required=True)
ap.add_argument("--dev", default="mps"); ap.add_argument("--out", default="out"); ap.add_argument("--chunk", type=int, default=20)
ap.add_argument("--h", type=float, default=0.025); ap.add_argument("--pause", type=float, default=0.3)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
GK = json.load(open(os.path.join(HERE, "gk17.json"))); x = np.array(GK["x"]); g8, _ = np.polynomial.legendre.leggauss(8)
unew = [(v + 1) / 2 for v in x if np.min(np.abs(g8 - v)) > 1e-9]; assert len(unew) == 9
e = Engine(a.mb, a.mi, a.items, device=a.dev, chunk=a.chunk)
MP = json.load(open(os.path.join(HERE, "epi_q15_modelpreds.json"))); assert MP["names"] == e.names
P = MP["panel_loci"]; grp = MP["groups"]; pidx = [e.names.index(p) for p in P]; K = e.K
dP = np.zeros(K); dP[pidx] = 1; dE = np.zeros(K); dL = np.zeros(K)
for p in P:
    if grp[p] == "E": dE[e.names.index(p)] = 1
    if grp[p] == "L": dL[e.names.index(p)] = 1
dlo = np.array([1.0 if l <= 10 else 0.0 for l in e.layer]); EYE = np.eye(K)
steps = [(f"gk_base_{k}", u * dP, [EYE[j] for j in pidx], P) for k, u in enumerate(unew)]
steps += [(f"gk_glob_{k}", u * np.ones(K), [dE, dL, np.ones(K), dlo], ["dE", "dL", "ones", "dlo"]) for k, u in enumerate(unew)]
json.dump(dict(unew=unew, h=a.h, steps=[s[0] for s in steps]), open(os.path.join(a.out, "meta_gk.json"), "w"))
total = sum(1 + 2 * len(c) for _, _, c, _ in steps); done = 0; ran = 0; t0all = time.time()
for name, pt, C, cn in steps:
    fn = os.path.join(a.out, name + ".npz")
    if os.path.exists(fn): done += 1 + 2 * len(C); continue
    t0 = time.time(); e.set_point(pt); f0, g0 = e.grad(); H = np.zeros((len(C), K))
    for c, v in enumerate(C):
        e.nudge(v, a.h); _, gp = e.grad(); time.sleep(a.pause)
        e.nudge(v, -2 * a.h); _, gm = e.grad(); time.sleep(a.pause)
        e.nudge(v, a.h); H[c] = (gp - gm) / (2 * a.h)
    n = 1 + 2 * len(C); done += n; ran += n
    np.savez(fn, a=pt, f0=f0, g0=g0, H=H, cols=np.array(cn), seconds=time.time() - t0)
    rate = (time.time() - t0all) / ran
    log(f"{name} f0 {f0:.4f} took {time.time() - t0:.0f}s ETA {time.strftime('%H:%M', time.localtime(time.time() + (total - done) * rate))} ({rate:.1f} s/grad, {total - done} left)")
log("ALL GK DONE")
