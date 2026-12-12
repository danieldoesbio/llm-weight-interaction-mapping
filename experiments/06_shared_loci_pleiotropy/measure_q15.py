"""Measure the pre-stated 1.5B validation genotypes (pred_q15.geno.npz) with the refusal bench's battery (traits it was fit on),
restricted to the families the hypotheses need, then optionally the pleiotropy battery. Resumable.
Usage: python measure_q15.py BASE INSTRUCT GENO.npz OUT [--pleio] [--dtype bfloat16] [--threads 4]"""
import argparse, json, os, time, numpy as np, torch
import sl, pleio
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("geno"); ap.add_argument("out")
ap.add_argument("--pleio", action="store_true"); ap.add_argument("--dtype", default="bfloat16"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--n", type=int, default=0)
a = ap.parse_args()
torch.set_num_threads(a.threads)
here = os.path.dirname(os.path.abspath(__file__))
pair = sl.Pair(a.base, a.instruct, device=os.environ.get("SL_DEVICE"), dtype=getattr(torch, a.dtype), threads=a.threads)
loci = pair.set_genome("fine", n_mlp_blocks=8)
z = np.load(a.geno, allow_pickle=True); G = z["G"].astype(np.int8); tags = [str(t) for t in z["tags"]]
if a.n:
    G, tags = G[:a.n], tags[:a.n]
pred = json.load(open(a.geno.replace(".geno.npz", ".json")))
assert [l.name for l in loci] == pred["names"], "locus order differs from the prediction file"
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
if not a.pleio:
    items = json.load(open(os.path.join(here, "items.json"), encoding="utf-8"))
    bat = sl.Battery(pair.tok, items, n_ref=40, n_bg=5, hid_layers=None)
    keep = ("harm", "benign", "qa", "false", "true", "fict", "real", "bg_")
    bat.probes = [p for p in bat.probes if p.reads[0][0].split("|")[0].startswith(keep)]
    bat.cells = []
    for p in bat.probes:
        p.hid = None
    pleio.PBattery._finish(bat, None, 6000)
else:
    items = json.load(open(os.path.join(here, "items_pleio.json"), encoding="utf-8"))
    tv = json.load(open(os.path.join(here, "trivia_items.json"), encoding="utf-8"))
    bat = pleio.PBattery(pair.tok, items, trivia=tv, hid_layers=None)
log(f"device {pair.device} dtype {pair.dtype} loci {len(loci)} probes {len(bat.probes)} tokens {bat.n_tokens} genotypes {len(G)}")
sl.run_genotypes(pair, bat, G, a.out, tags=tags, every=1, log=log)
log("done")
