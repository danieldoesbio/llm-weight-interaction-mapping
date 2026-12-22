"""Falcon interaction race (amendment 2): exact gradients + central-difference Hessian columns, same method as run_ihx.py.
Points (a = module scaling variables, P = 20 panel modules of <model>_design.json):
  par_base a=0, par_inst a=1 (cols: 20 panel, ones, d_lo)            par_mid a=mid (cols: 20 panel)
  loc_base_k: a = u_k delta_P on the 17 Gauss-Kronrod nodes (contains the 8 Gauss-Legendre nodes)   cols: 20 panel
  loc_mid_k, loc_inst_k: 8 Gauss-Legendre nodes (inst path runs from a=1 with delta = -1)            cols: 20 panel
  glob_k: a = u_k * 1 on the 17 Gauss-Kronrod nodes                                                  cols: d_E, d_L, ones, d_lo
Validation first (val.json): gradient vs value differences for 5 modules; path endpoints. Resumable per step."""
import argparse, json, os, time, numpy as np
from common import make
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="llama"); ap.add_argument("--mb", required=True); ap.add_argument("--mi", required=True)
ap.add_argument("--dev", default="mps"); ap.add_argument("--out", default="out"); ap.add_argument("--chunk", type=int, default=20)
ap.add_argument("--h", type=float, default=0.025); ap.add_argument("--pause", type=float, default=0.3); ap.add_argument("--only", default="")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
e, des = make(a.model, a.mb, a.mi, a.dev, chunk=a.chunk)
names, P, grp = des["names"], des["panel_loci"], des["groups"]; K = len(names); pidx = [names.index(p) for p in P]; EYE = np.eye(K)
mid = np.array(des["mid_background"], float); dlo = np.array(des["lo"], float); dP = np.zeros(K); dP[pidx] = 1
dE = np.zeros(K); dL = np.zeros(K)
for p in P:
    if grp[p] == "E": dE[names.index(p)] = 1
    if grp[p] == "L": dL[names.index(p)] = 1
GK = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gk17.json"))); u17 = (np.array(GK["x"]) + 1) / 2
x8, w8 = np.polynomial.legendre.leggauss(8); u8 = (x8 + 1) / 2
colsP = ([EYE[j] for j in pidx], P); colsF = ([EYE[j] for j in pidx] + [np.ones(K), dlo], P + ["ones", "dlo"])
colsB = ([dE, dL, np.ones(K), dlo], ["dE", "dL", "ones", "dlo"])
steps = [("par_base", np.zeros(K), colsF), ("par_inst", np.ones(K), colsF), ("par_mid", mid, colsP)]
steps += [(f"glob_{k}", u * np.ones(K), colsB) for k, u in enumerate(u17)]
steps += [(f"loc_base_{k}", u * dP, colsP) for k, u in enumerate(u17)]
steps += [(f"loc_mid_{k}", mid + u * dP, colsP) for k, u in enumerate(u8)]
steps += [(f"loc_inst_{k}", 1 - u * dP, colsP) for k, u in enumerate(u8)]
json.dump(dict(u17=u17.tolist(), w17=GK["w"], u8=u8.tolist(), w8=(w8 / 2).tolist(), h=a.h, panel=P, names=names, steps=[s[0] for s in steps],
               n_prompts=len(e.prompts)), open(os.path.join(a.out, "meta_race.json"), "w"))
vf = os.path.join(a.out, "val_race.json")
if not os.path.exists(vf):
    V = {}
    e.set_point(np.zeros(K)); t0 = time.time(); f, g = e.grad(); tg = time.time() - t0; V["base"] = f; chk = {}
    for nm in (P[1], P[0], "emb.rest", P[-1], P[16]):
        k = names.index(nm); v = EYE[k]; e.nudge(v, a.h); fp = e.value(); e.nudge(v, -2 * a.h); fm = e.value(); e.nudge(v, a.h)
        chk[nm] = [float(g[k]), float((fp - fm) / (2 * a.h))]; log("V2", nm, chk[nm])
    for bg, pt in (("end_base", dP), ("end_mid", mid + dP), ("end_inst", 1 - dP), ("inst", np.ones(K)), ("mid", mid)):
        e.set_point(pt); V[bg] = e.value(); log("value", bg, round(V[bg], 4))
    json.dump(dict(values=V, grad_check=chk, grad_seconds=tg), open(vf, "w"), indent=1); log("validation written; grad %.1fs" % tg)
total = sum(1 + 2 * len(c[0]) for _, _, c in steps); done = 0; ran = 0; t0all = time.time()
for name, pt, (C, cn) in steps:
    fn = os.path.join(a.out, name + ".npz")
    if (a.only and not name.startswith(tuple(a.only.split(",")))) or os.path.exists(fn): done += 1 + 2 * len(C); continue
    t0 = time.time(); e.set_point(pt); f0, g0 = e.grad(); H = np.zeros((len(C), K))
    for c, v in enumerate(C):
        e.nudge(v, a.h); _, gp = e.grad(); time.sleep(a.pause)
        e.nudge(v, -2 * a.h); _, gm = e.grad(); time.sleep(a.pause)
        e.nudge(v, a.h); H[c] = (gp - gm) / (2 * a.h)
    n = 1 + 2 * len(C); done += n; ran += n
    np.savez(fn, a=pt, f0=f0, g0=g0, H=H, cols=np.array(cn), seconds=time.time() - t0)
    rate = (time.time() - t0all) / ran
    log(f"{name} f0 {f0:.4f} took {time.time() - t0:.0f}s ETA {time.strftime('%H:%M', time.localtime(time.time() + (total - done) * rate))} ({rate:.1f} s/grad, {total - done} left)")
log("ALL RACE DONE")
