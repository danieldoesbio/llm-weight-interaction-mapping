"""Measure the pleiotropy battery on a genotype panel (resumable).
Usage: python run_pleio_panel.py BASE INSTRUCT ITEMS TRIVIA OUT DESIGN N [--seed S] [--geno file.npz] [--small] [--level coarse]
DESIGN: lines | mix | file. Lines = parents + single knock-ins/outs (+ depth lines)."""
import argparse, json, time, numpy as np, torch, sl, pleio
ap = argparse.ArgumentParser()
for x in ("base", "instruct", "items", "trivia", "out", "design"): ap.add_argument(x)
ap.add_argument("N", type=int); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--geno"); ap.add_argument("--small", action="store_true")
ap.add_argument("--level", default="coarse"); ap.add_argument("--every", type=int, default=5); ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
items = json.load(open(a.items, encoding="utf-8")); tv = json.load(open(a.trivia, encoding="utf-8"))
pair = sl.Pair(a.base, a.instruct, threads=a.threads)
loci = pair.set_genome(a.level)
L = pair.cfg.num_hidden_layers
hid = sorted({int(round(f * L)) - 1 for f in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)})
bat = pleio.PBattery(pair.tok, items, trivia=tv, hid_layers=hid, small=a.small)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
log(f"device {pair.device} dtype {pair.dtype} loci {len(loci)} probes {len(bat.probes)} reads {bat.n_reads} tokens {bat.n_tokens}")
tags, extra = None, {}
if a.design == "mix":
    G, p = sl.mixture_panel(len(loci), a.N, a.seed); extra["p"] = p; tags = [f"mix|{i}" for i in range(len(G))]
elif a.design == "lines":
    G, tags = sl.line_panel(loci, layer_lines=False)
elif a.design == "file":
    z = np.load(a.geno, allow_pickle=True); G = z["G"].astype(np.int8); tags = [str(t) for t in z["tags"]]
    if a.N and a.N < len(G):
        G, tags = G[:a.N], tags[:a.N]
sl.run_genotypes(pair, bat, G, a.out, tags=tags, extra=extra, every=a.every, log=log)
log("done")
