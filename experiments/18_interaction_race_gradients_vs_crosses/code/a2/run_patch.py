"""Activation-patching baseline (amendment 2). For each background (base, mid, Instruct) and each of the 20 panel modules,
replace the module's output (attn or mlp block output; all positions) with the output of the same module in the OTHER
parent's full forward pass on the same prompt (donor = the parent whose version a weight swap would bring in), singly and
for all 190 pairs. emb.rest (a lookup table) and layer-norm modules (a gain on the residual stream, whose output carries every
upstream difference) have no separable output of their own, so for them the baseline uses the weight swap itself.
Also the E x L block term by patching the whole E and L sets. Output out/patch_<model>.npz (per-prompt values)."""
import argparse, itertools, os, time, numpy as np
from common import make
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--mb", required=True); ap.add_argument("--mi", required=True)
ap.add_argument("--dev", default="mps"); ap.add_argument("--out", default="out"); ap.add_argument("--chunk", type=int, default=20)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
fn = os.path.join(a.out, f"patch_{a.model}.npz")
if os.path.exists(fn): log("patch already done"); raise SystemExit
e, des = make(a.model, a.mb, a.mi, a.dev, chunk=a.chunk)
names, P, grp = des["names"], des["panel_loci"], des["groups"]; K = len(names); ix = names.index
mid = np.array(des["mid_background"], float); pairs = list(itertools.combinations(range(20), 2))[:int(os.environ.get("IHX_PAIRS", 190))]   # env: smoke test only
Eset = [p for p in P if grp[p] == "E"]; Lset = [p for p in P if grp[p] == "L"]
out = {}; t0 = time.time(); nrun = 0
for bg, b in (("base", np.zeros(K)), ("mid", mid), ("inst", np.ones(K))):
    SW = [p for p in P if p == "emb.rest" or p.endswith(".norm")]; mods = [p for p in P if p not in SW]
    C = {}
    for side in (0, 1):    # donor parent: 0 base, 1 Instruct; needed for modules whose background state is the other one
        need = [p for p in mods if b[ix(p)] != side]
        if need: C[side] = e.cache_donor(np.full(K, float(side)), need)
    e.set_point(b)
    def run(S):
        global nrun
        Cm = {p: C[1 - int(b[ix(p)])] for p in S if p not in SW}
        sw = np.zeros(K)
        for p in S:
            if p in SW: sw[ix(p)] = 1 - 2 * b[ix(p)]
        if sw.any(): e.nudge(sw, 1.0)
        e.patch = Cm; sp, e.share_prefix = e.share_prefix, False
        try: v = e.value(per_prompt=True)
        finally:
            e.patch = {}; e.share_prefix = sp
            if sw.any(): e.nudge(sw, -1.0)
        nrun += 1; return v
    f0 = run([]); y1 = np.stack([run([p]) for p in P]); y2 = np.stack([run([P[i], P[j]]) for i, j in pairs])
    blk = dict(E=run(Eset), L=run(Lset), EL=run(Eset + Lset))
    out[bg] = dict(f0=f0, y1=y1, y2=y2, **{f"blk_{k}": v for k, v in blk.items()})
    eps = y2.mean(1) - y1.mean(1)[[i for i, _ in pairs]] - y1.mean(1)[[j for _, j in pairs]] + f0.mean()
    log(f"{a.model} {bg}: f0 {f0.mean():.4f}, {nrun} forwards, {(time.time() - t0) / nrun:.2f} s each; mean eps {eps.mean():+.3f}")
    del C
np.savez(fn, panel=np.array(P), **{f"{bg}__{k}": v for bg, d in out.items() for k, v in d.items()})
log("PATCH DONE", a.model)
