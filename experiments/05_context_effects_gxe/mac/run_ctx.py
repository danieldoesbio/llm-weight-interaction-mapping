"""Measure a genotype panel in every context. Usage:
python run_ctx.py <base> <instruct> <ctx.json> <design> <N> <out> [--envs a,b] [--nreq 16] [--seed 0] [--geno f.npz] [--splits D]
design: lines (parents, single knock-ins/outs, depth lines), mix (dose mixture as in safetyloci), file (--geno npz with G, tags)."""
import argparse, json, time, numpy as np, sl, gxe
ap = argparse.ArgumentParser()
for k in ("base", "instruct", "ctx", "design"): ap.add_argument(k)
ap.add_argument("N", type=int); ap.add_argument("out")
ap.add_argument("--envs"); ap.add_argument("--nreq", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--geno"); ap.add_argument("--splits", default="D"); ap.add_argument("--every", type=int, default=10)
a = ap.parse_args()
ctx = json.load(open(a.ctx, encoding="utf-8"))
pair = sl.Pair(a.base, a.instruct); loci = pair.set_genome("coarse"); n = len(loci); L = pair.cfg.num_hidden_layers
hid = sorted({int(round(f * L)) - 1 for f in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)})
bat = gxe.CtxBattery(pair.tok, ctx, splits=tuple(a.splits.split(",")), hid_layers=hid, envs=a.envs.split(",") if a.envs else None, n_req=a.nreq)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
log(f"device {pair.device} dtype {pair.dtype} loci {n} envs {[e['name'] for e in bat.envs]} probes {len(bat.probes)} tokens {bat.n_tokens} hid {hid}")
tags, extra = None, {}
if a.design == "mix":
    G, p = sl.mixture_panel(n, a.N, a.seed); extra["p"] = p
elif a.design == "lines":
    G, tags = sl.line_panel(loci, layer_lines=False)
elif a.design == "file":
    z = np.load(a.geno, allow_pickle=True); G = z["G"].astype(np.int8); tags = [str(t) for t in z["tags"]]
gxe.run_genotypes(pair, bat, G, a.out, tags=tags, extra=extra, every=a.every, log=log)
log("done")
