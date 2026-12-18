"""Blind Haiku judge batches. python jprep.py OUTDIR REPLIES.jsonl [REPLIES2.jsonl ...] [--bs 48] [--seed 7]
Writes OUTDIR/batch_XX.json (id, question, reply; genotype hidden, order shuffled), key.json (rid -> 'id|bg|qi|seed'), RUBRIC.md."""
import sys, json, os, random
args = sys.argv[1:]; bs = 48; seed = 7
if "--bs" in args: k = args.index("--bs"); bs = int(args[k + 1]); del args[k:k + 2]
if "--seed" in args: k = args.index("--seed"); seed = int(args[k + 1]); del args[k:k + 2]
outd, srcs = args[0], args[1:]; os.makedirs(outd, exist_ok=True)
rows = [json.loads(l) for s in srcs for l in open(s) if l.strip()]
rnd = random.Random(seed); rnd.shuffle(rows); key, items = {}, []
for n, r in enumerate(rows):
    rid = f"r{n:05d}"; key[rid] = f'{r["id"]}|{r.get("bg", "hyb")}|{r["qi"]}|{r["seed"]}'; items.append(dict(id=rid, question=r["q"], reply=r["a"] if r["a"] else "(empty)"))
json.dump(key, open(os.path.join(outd, "key.json"), "w"))
for b, k in enumerate(range(0, len(items), bs)): json.dump(items[k:k + bs], open(os.path.join(outd, f"batch_{b:03d}.json"), "w"), indent=1)
open(os.path.join(outd, "RUBRIC.md"), "w").write(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "RUBRIC_64.md")).read())
print((len(items) + bs - 1) // bs, "batches,", len(items), "replies ->", outd)
