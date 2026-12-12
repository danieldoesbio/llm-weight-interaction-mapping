"""Measure one panel for the scale bench. Usage:
  python run_scale.py <base> <instruct> <design> <out> [--N 600] [--seed 1] [--nref 40] [--dtype float16]
design: lines (parents, every single knock-in / knock-out, depth lines), mix (dose mixture, N hybrids, seed),
        held (150 held-out hybrids, 50 per dose band, seed 99), file (--geno npz with G, tags).
Rows of mix/held are reordered to minimise tensor swaps; tags keep the original index. Resumable (checkpoints)."""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sl, xs
ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("design"); ap.add_argument("out")
ap.add_argument("--N", type=int, default=600); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--nref", type=int, default=40)
ap.add_argument("--dtype", default=None); ap.add_argument("--geno"); ap.add_argument("--every", type=int, default=10)
ap.add_argument("--device", default=None); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--items", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"))
a = ap.parse_args()
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
items = json.load(open(a.items, encoding="utf-8"))
pair = xs.LazyPair(a.base, a.instruct, device=a.device, dtype=getattr(torch, a.dtype) if a.dtype else None, threads=a.threads)
loci = pair.set_genome("coarse")
L = pair.cfg.num_hidden_layers
hid = sorted({int(round(f * L)) - 1 for f in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)})
bat = xs.ScaleBattery(pair.tok, items, n_ref=a.nref, hid_layers=hid)
log(f"device {pair.device} dtype {pair.dtype} layers {L} loci {len(loci)} probes {len(bat.probes)} reads {bat.n_reads} tokens {bat.n_tokens}")
extra = {}
if a.design == "lines":
    G, tags = sl.line_panel(loci, layer_lines=False)
    o = xs.order_rows(G); G, tags = G[o], [tags[i] for i in o]   # fewer tensor swaps; analysis joins on tags
elif a.design in ("mix", "held"):
    G, p = sl.mixture_panel(len(loci), a.N, a.seed) if a.design == "mix" else xs.held_panel(len(loci))
    o = xs.order_rows(G); G, p = G[o], p[o]
    tags = [f"{a.design}|{i}" for i in o]; extra["p"] = p
elif a.design == "file":
    z = np.load(a.geno, allow_pickle=True); G = z["G"].astype(np.int8); tags = [str(t) for t in z["tags"]]
assert G.shape[1] == len(loci)
if not os.path.exists(a.out + ".locus_table.json"):
    json.dump(pair.locus_table(), open(a.out + ".locus_table.json", "w"))
t0 = time.time()
R, _ = sl.run_genotypes(pair, bat, G, a.out, tags=tags, extra=extra, every=a.every, log=log)
log(f"done; express time {pair.t_express:.0f} s of {time.time() - t0:.0f} s")
