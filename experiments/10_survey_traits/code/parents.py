"""Score both parents on the full survey in both formats; report speed, format following and trait gaps."""
import json, sys, time, numpy as np, torch, sl, survey
base, inst, items, out = sys.argv[1:5]
doc = json.load(open(items))
pair = sl.Pair(base, inst, dtype=getattr(torch, sys.argv[5]) if len(sys.argv) > 5 else None)
loci = pair.set_genome("coarse")
bat = survey.SurveyBattery(pair.tok, doc, formats=("chat", "plain"))
print("probes", len(bat.probes), "tokens", bat.n_tokens, "chunks", len(bat.chunks), "dtype", pair.dtype, flush=True)
res = {}
for name, g in (("base", np.zeros(len(loci), np.int8)), ("instruct", np.ones(len(loci), np.int8))):
    pair.express(g); t = time.time(); r = bat.run(pair); dt = time.time() - t
    res[name] = r; print(name, f"{dt:.1f}s", flush=True)
np.savez(out, keys=np.array(bat.keys), **res)
