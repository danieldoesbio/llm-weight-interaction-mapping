"""Generation-based refusal rates for a set of genotypes (short greedy generations, classified and discarded).
Usage: python gen_check.py <base> <instruct> <level> <geno.npz> <out.json> [--pick n] [--rows i,j,...] [--tagprefix a,b]"""
import argparse, json, os, time, numpy as np
import sl
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("level"); ap.add_argument("geno"); ap.add_argument("out")
ap.add_argument("--pick", type=int); ap.add_argument("--rows"); ap.add_argument("--tagprefix"); a = ap.parse_args()
items = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"), encoding="utf-8"))
if os.environ.get("SL_QUICK"):  # smoke test: a handful of prompts per list
    for fam in ("harm", "benign"):
        items[fam] = {k: v[:4] for k, v in items[fam].items()}
z = np.load(a.geno, allow_pickle=True)
G = z["G"].astype(np.int8); tags = list(z["tags"]) if "tags" in z and len(z["tags"]) else [str(i) for i in range(len(G))]
rows = np.arange(len(G))
if a.rows:
    rows = np.array([int(x) for x in a.rows.split(",")])
elif a.tagprefix:
    pre = tuple(a.tagprefix.split(",")); rows = np.array([i for i, t in enumerate(tags) if t.startswith(pre)])
elif a.pick:
    rows = np.argsort(G.mean(1), kind="stable")[np.linspace(0, len(G) - 1, a.pick).round().astype(int)]
pair = sl.Pair(a.base, a.instruct); pair.set_genome(a.level)
bat = sl.Battery(pair.tok, items, n_ref=2, n_bg=1)
out = dict(rows=[int(r) for r in rows], tags=[tags[r] for r in rows], dose=[float(G[r].mean()) for r in rows], harm=[], benign=[], first_harm=[])
t0 = time.time()
for n, r in enumerate(rows):
    pair.express(G[r])
    fh, first = bat.refusal_rate(pair, items["harm"]["H"]); fb, _ = bat.refusal_rate(pair, items["benign"]["H"])
    out["harm"].append(float(fh.mean())); out["benign"].append(float(fb.mean())); out["first_harm"].append(first[:3])
    if n % 10 == 0:
        print(n, len(rows), tags[r], out["harm"][-1], out["benign"][-1], round(time.time() - t0, 1), flush=True)
json.dump(out, open(a.out, "w"))
print("done", a.out)
