"""python run_ref.py <base> <instruct> <geno.npz> <out> [--tags-prefix a,b] ; resumable, refusal-only battery."""
import argparse, json, os, time, numpy as np, torch, sl
from refbat import RefBattery
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("geno"); ap.add_argument("out")
ap.add_argument("--prefixes", default=""); ap.add_argument("--nref", type=int, default=20); ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
items = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"), encoding="utf-8"))
z = np.load(a.geno, allow_pickle=True); G, tags = z["G"].astype(np.int8), [str(t) for t in z["tags"]]
if a.prefixes:
    keep = [i for i, t in enumerate(tags) if t.startswith(tuple(a.prefixes.split(",")))]
    G, tags = G[keep], [tags[i] for i in keep]
pair = sl.Pair(a.base, a.instruct, device="cpu", threads=a.threads)
loci = pair.set_genome("coarse"); assert G.shape[1] == len(loci)
bat = RefBattery(pair.tok, items, n_ref=a.nref, hid_layers=[6, 10, 14, 19, 23, 27])
print(time.strftime("%H:%M:%S"), "genotypes", len(G), "dtype", pair.dtype, "tokens", bat.n_tokens, flush=True)
sl.run_genotypes(pair, bat, G, a.out, tags=tags, every=2, log=lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True))
print("done", flush=True)
