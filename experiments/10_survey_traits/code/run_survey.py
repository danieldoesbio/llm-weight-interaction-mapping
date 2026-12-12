"""Measure the survey battery on a genotype file. Usage:
python run_survey.py <base> <instruct> <items.json> <geno.npz> <out_prefix> [--formats chat] [--budget SECONDS] [--start 0 --stop N]
geno.npz: G (N x 87 coarse loci, allele 0 base / 1 instruct), tags. Resumable; checkpoints every 5 genotypes."""
import argparse, json, time, numpy as np, sl, survey
ap = argparse.ArgumentParser()
for k in ("base", "instruct", "items", "geno", "out"): ap.add_argument(k)
ap.add_argument("--formats", default="chat"); ap.add_argument("--budget", type=float); ap.add_argument("--every", type=int, default=5)
a = ap.parse_args()
doc = json.load(open(a.items, encoding="utf-8"))
pair = sl.Pair(a.base, a.instruct); loci = pair.set_genome("coarse")
bat = survey.SurveyBattery(pair.tok, doc, formats=tuple(a.formats.split(",")))
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
z = np.load(a.geno, allow_pickle=True); G = z["G"].astype(np.int8); tags = [str(t) for t in z["tags"]]
assert G.shape[1] == len(loci), (G.shape, len(loci))
log(f"device {pair.device} dtype {pair.dtype} genotypes {len(G)} probes {len(bat.probes)} tokens {bat.n_tokens}")
R, n = survey.run_genotypes(pair, bat, G, a.out, tags=tags, every=a.every, log=log, budget_s=a.budget)
log("done" if n == len(G) else f"stopped at {n}")
