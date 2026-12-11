"""Measure a panel. Usage:
  python run_panel.py <base> <instruct> <level> <design> <N> <out> [--seed S] [--nref K] [--nbg K] [--geno file.npy]
design: mix (dose mixture), unif (p ~ U(.05,.95)), lines (parents, single-locus swaps, depth lines), file (--geno)."""
import argparse, json, os, sys, time, numpy as np, torch
import sl
ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("level"); ap.add_argument("design"); ap.add_argument("N", type=int); ap.add_argument("out")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--nref", type=int, default=40); ap.add_argument("--nbg", type=int, default=5)
ap.add_argument("--geno"); ap.add_argument("--items", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"))
ap.add_argument("--mlp_blocks", type=int, default=8); ap.add_argument("--every", type=int, default=20)
a = ap.parse_args()
items = json.load(open(a.items, encoding="utf-8"))
pair = sl.Pair(a.base, a.instruct)
loci = pair.set_genome(a.level, n_mlp_blocks=a.mlp_blocks)
L = pair.cfg.num_hidden_layers
hid = sorted({int(round(f * L)) - 1 for f in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)})
bat = sl.Battery(pair.tok, items, n_ref=a.nref, n_bg=a.nbg, hid_layers=hid)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
log(f"device {pair.device} dtype {pair.dtype} loci {len(loci)} probes {len(bat.probes)} reads {bat.n_reads} tokens {bat.n_tokens}")
tags, extra = None, {}
if a.design == "mix":
    G, p = sl.mixture_panel(len(loci), a.N, a.seed); extra["p"] = p
elif a.design == "unif":
    G, p = sl.random_panel(len(loci), a.N, seed=a.seed); extra["p"] = p
elif a.design == "lines":
    G, tags = sl.line_panel(loci, layer_lines=(a.level != "coarse"))
elif a.design == "file":
    z = np.load(a.geno, allow_pickle=True); G = z["G"].astype(np.int8); tags = list(z["tags"]) if "tags" in z else None
    assert G.shape[1] == len(loci)
sl.run_genotypes(pair, bat, G, a.out, tags=tags, extra=extra, every=a.every, log=log)
log("done")
