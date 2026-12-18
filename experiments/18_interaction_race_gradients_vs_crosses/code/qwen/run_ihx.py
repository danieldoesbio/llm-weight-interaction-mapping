"""Interaction race run: validation gates, then gradients + central-difference Hessian columns at every point.
Resumable: each step writes out/<step>.npz and is skipped when present. Usage:
  python run_ihx.py --mb MODELS/Qwen2.5-1.5B --mi MODELS/Qwen2.5-1.5B-Instruct --items items.json --dev mps --out out
Points (a = 87 module scaling variables; P = the 20 panel modules):
  par_base a=0, par_inst a=1 (columns: 20 panel e_j, all-ones, d_lo)   par_mid a=mid (columns: 20 panel e_j)
  loc_<bg>_<k>: a = bg + u_k * delta_P (delta = +1 for base/mid, -1 for inst), Gauss-Legendre 8 nodes, columns: 20 panel
  glob_<k>:  a = u_k * 1, Gauss-Legendre 8 nodes, columns: 20 panel, all-ones, d_lo
  glob4_<k>: same on Gauss-Legendre 4 nodes (quadrature check)"""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ihx import Engine
ap = argparse.ArgumentParser()
ap.add_argument("--mb", required=True); ap.add_argument("--mi", required=True); ap.add_argument("--items", required=True)
ap.add_argument("--dev", default="mps"); ap.add_argument("--out", default="out"); ap.add_argument("--chunk", type=int, default=20)
ap.add_argument("--h", type=float, default=0.025); ap.add_argument("--pause", type=float, default=0.3); ap.add_argument("--only", default="")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
e = Engine(a.mb, a.mi, a.items, device=a.dev, chunk=a.chunk)
MP = json.load(open(os.path.join(HERE, "epi_q15_modelpreds.json"))); assert MP["names"] == e.names
P = MP["panel_loci"]; pidx = [e.names.index(p) for p in P]; K = e.K
mid = np.array(MP["mid_background"], float); dP = np.zeros(K); dP[pidx] = 1
dlo = np.array([1.0 if l <= 10 else 0.0 for l in e.layer])          # layers <= 10 incl. embeddings (lo10 block)
geno = np.load(os.path.join(HERE, "epi_q15_geno.npz"), allow_pickle=True); GT = {str(t): g.astype(float) for t, g in zip(geno["tags"], geno["G"])}
assert np.array_equal(GT["lo10|bg"], dlo) and np.array_equal(GT["mid|bg"], mid)
EYE = np.eye(K)
cols_full = [EYE[j] for j in pidx] + [np.ones(K), dlo]; cols_full_names = P + ["ones", "dlo"]
cols_p = [EYE[j] for j in pidx]
x8, w8 = np.polynomial.legendre.leggauss(8); u8, w8 = (x8 + 1) / 2, w8 / 2
x4, w4 = np.polynomial.legendre.leggauss(4); u4, w4 = (x4 + 1) / 2, w4 / 2
steps = [("par_base", np.zeros(K), "full"), ("par_mid", mid, "p"), ("par_inst", np.ones(K), "full")]
for bg, b0, sgn in (("base", np.zeros(K), 1), ("mid", mid, 1), ("inst", np.ones(K), -1)):
    steps += [(f"loc_{bg}_{k}", b0 + sgn * u * dP, "p") for k, u in enumerate(u8)]
steps += [(f"glob_{k}", u * np.ones(K), "full") for k, u in enumerate(u8)]
steps += [(f"glob4_{k}", u * np.ones(K), "full") for k, u in enumerate(u4)]
json.dump(dict(u8=u8.tolist(), w8=w8.tolist(), u4=u4.tolist(), w4=w4.tolist(), h=a.h, panel=P, pidx=pidx, names=e.names, layer=e.layer,
               cols_full=cols_full_names, steps=[s[0] for s in steps], n_tokens=e.n_tokens, n_prompts=len(e.prompts)), open(os.path.join(a.out, "meta.json"), "w"))
n_grad_total = sum(1 + 2 * (22 if c == "full" else 20) for _, _, c in steps); done_grads = 0; t_start = time.time(); grads_this_run = 0
def eta():
    if grads_this_run == 0: return "?"
    rate = (time.time() - t_start) / grads_this_run; left = (n_grad_total - done_grads) * rate
    return time.strftime("%H:%M", time.localtime(time.time() + left)) + f" ({rate:.1f} s/grad, {n_grad_total - done_grads} grads left)"

# ---------------- validation gates (V1 values at designed genotypes, V2 gradient vs value differences)
vf = os.path.join(a.out, "val.json")
if not os.path.exists(vf):
    V = {}
    for t in ["base|bg", "inst|bg", "mid|bg", "lo10|bg", "hi10|bg", "base|1|L1.mlp", "base|2|L0.mlp|L1.mlp", "base|2|L0.mlp|L0.attn", "mod|E9", "mod|L8", "mod|E9+L8", "mod|inst-E9-L8"]:
        e.set_point(GT[t]); V[t] = e.value(); log("V1", t, round(V[t], 4))
    e.set_point(np.zeros(K)); t0 = time.time(); f, g = e.grad(); tg = time.time() - t0
    chk = {}
    for nm in ("L1.mlp", "L0.attn", "emb.rest", "L2.norm", "L27.mlp"):
        k = e.names.index(nm); v = EYE[k]; e.nudge(v, a.h); fp = e.value(); e.nudge(v, -2 * a.h); fm = e.value(); e.nudge(v, a.h)
        chk[nm] = [float(g[k]), float((fp - fm) / (2 * a.h))]; log("V2", nm, chk[nm])
    for bg, b0, sgn in (("base", np.zeros(K), 1), ("mid", mid, 1), ("inst", np.ones(K), -1)):
        e.set_point(b0 + sgn * dP); V[f"end_{bg}"] = e.value(); log("endpoint", bg, round(V[f"end_{bg}"], 4))
    json.dump(dict(values=V, grad_check=chk, grad_seconds=tg), open(vf, "w"), indent=1)
    log("validation written; grad took %.1fs" % tg)

for name, pt, ck in steps:
    fn = os.path.join(a.out, name + ".npz"); nc = 22 if ck == "full" else 20
    if a.only and not name.startswith(tuple(a.only.split(","))): continue
    if os.path.exists(fn): done_grads += 1 + 2 * nc; continue
    t0 = time.time(); e.set_point(pt); f0, g0 = e.grad(); grads_this_run += 1; done_grads += 1
    C = cols_full if ck == "full" else cols_p; H = np.zeros((nc, K)); FP = np.zeros(nc); FM = np.zeros(nc)
    for c, v in enumerate(C):
        e.nudge(v, a.h); FP[c], gp = e.grad(); time.sleep(a.pause)
        e.nudge(v, -2 * a.h); FM[c], gm = e.grad(); time.sleep(a.pause)
        e.nudge(v, a.h); H[c] = (gp - gm) / (2 * a.h); grads_this_run += 2; done_grads += 2
    np.savez(fn, a=pt, f0=f0, g0=g0, H=H, fp=FP, fm=FM, cols=np.array(cols_full_names if ck == "full" else P), seconds=time.time() - t0)
    log(f"{name} f0 {f0:.4f} took {time.time() - t0:.0f}s  ETA {eta()}")
log("ALL STEPS DONE")
