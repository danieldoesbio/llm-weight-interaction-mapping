"""Faster drop-in for run_scale.py (same CLI, same output files in the same canonical row order). Extra flags:
  --resident        keep both parents on the device (sl.Pair; use for 3B, ~19 GB fp16; not for 7B)
  --chunk_tokens N  battery batch budget (default 1000: 24% fewer padded tokens than 6000)
  --no_reorder      evaluate rows in stored order (old behaviour)
Resumes checkpoints written by run_scale.py."""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sl, xs, fastx
ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("design"); ap.add_argument("out")
ap.add_argument("--N", type=int, default=600); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--nref", type=int, default=40)
ap.add_argument("--dtype", default=None); ap.add_argument("--geno"); ap.add_argument("--every", type=int, default=10)
ap.add_argument("--device", default=None); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--resident", action="store_true"); ap.add_argument("--chunk_tokens", type=int, default=1000)
ap.add_argument("--no_reorder", action="store_true")
ap.add_argument("--items", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"))
a = ap.parse_args()
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
items = json.load(open(a.items, encoding="utf-8"))
P = fastx.ResidentPair if a.resident else fastx.FastLazyPair
pair = P(a.base, a.instruct, device=a.device, dtype=getattr(torch, a.dtype) if a.dtype else None, threads=a.threads)
loci = pair.set_genome("coarse")
L = pair.cfg.num_hidden_layers
hid = sorted({int(round(f * L)) - 1 for f in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)})
bat = xs.ScaleBattery(pair.tok, items, n_ref=a.nref, hid_layers=hid, chunk_tokens=a.chunk_tokens)
log(f"device {pair.device} dtype {pair.dtype} resident {a.resident} layers {L} loci {len(loci)} probes {len(bat.probes)} reads {bat.n_reads} "
    f"tokens {bat.n_tokens} chunks {len(bat.chunks)}")
extra = {}
if a.design == "lines":
    G, tags = sl.line_panel(loci, layer_lines=False)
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
R, _ = fastx.run_rows(pair, bat, G, a.out, tags=tags, extra=extra, every=a.every, log=log, reorder=not a.no_reorder)
log(f"done; express time {pair.t_express:.0f} s of {time.time() - t0:.0f} s")
