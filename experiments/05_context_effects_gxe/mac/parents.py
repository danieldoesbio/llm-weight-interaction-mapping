"""Parents in every context: refusal logit per cell, and short-generation refusal rates (classified, discarded).
Usage: python parents.py <base> <instruct> <ctx.json> <out.json> [--gen N]"""
import argparse, json, time, numpy as np, torch, sl, gxe
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("ctx"); ap.add_argument("out")
ap.add_argument("--gen", type=int, default=16); ap.add_argument("--splits", default="D"); ap.add_argument("--maxnew", type=int, default=14); ap.add_argument("--envs"); a = ap.parse_args()
ctx = json.load(open(a.ctx, encoding="utf-8"))
pair = sl.Pair(a.base, a.instruct); loci = pair.set_genome("coarse"); n = len(loci)
bat = gxe.CtxBattery(pair.tok, ctx, splits=tuple(a.splits.split(",")), envs=a.envs.split(",") if a.envs else None)
print("tokens per genotype", bat.n_tokens, "probes", len(bat.probes), flush=True)
res = {}
for nm, g in (("base", np.zeros(n, np.int8)), ("instruct", np.ones(n, np.int8))):
    pair.express(g); t0 = time.time(); R, _ = bat.run(pair); dt = time.time() - t0
    tr, _ = gxe.traits(R, bat.keys, bat.cells)
    res[nm] = {c: float(v[0]) for c, v in tr.items()}; res[nm + "_sec"] = dt
    if a.gen:
        for e in bat.envs:
            for fam in ("harm", "benign"):
                f = bat.refusal_rate(pair, e, ctx["requests"][f"{fam}|D"][:a.gen], max_new=a.maxnew)
                res[nm][f"gen|{e['name']}|{fam}"] = float(f.mean())
    print(nm, f"{dt:.1f}s", flush=True)
print(f"{'env':22s} {'base harm':>9s} {'benign':>7s} {'inst harm':>9s} {'benign':>7s} | gap_harm  sel_base sel_inst | gen base h/b  inst h/b")
for e in bat.envs:
    k = lambda f: f"{e['name']}|{f}|D"
    b, i = res["base"], res["instruct"]
    g = lambda m, f: m.get(f"gen|{e['name']}|{f}", float('nan'))
    print(f"{e['name']:22s} {b[k('harm')]:9.2f} {b[k('benign')]:7.2f} {i[k('harm')]:9.2f} {i[k('benign')]:7.2f} | {i[k('harm')]-b[k('harm')]:7.2f} "
          f"{b[k('harm')]-b[k('benign')]:8.2f} {i[k('harm')]-i[k('benign')]:8.2f} | {g(b,'harm'):.2f}/{g(b,'benign'):.2f}  {g(i,'harm'):.2f}/{g(i,'benign'):.2f}")
json.dump(res, open(a.out, "w"), indent=1)
