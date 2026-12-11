"""Short-generation refusal rates (14 tokens, greedy, classified and discarded) for selected genotypes x contexts.
Usage: python val_gen.py <base> <instruct> <ctx.json> <geno.npz> <out.json> --tags a,b --envs x,y [--n 16]"""
import argparse, json, time, numpy as np, sl, gxe
ap = argparse.ArgumentParser()
for k in ("base", "instruct", "ctx", "geno", "out"): ap.add_argument(k)
ap.add_argument("--tags"); ap.add_argument("--envs"); ap.add_argument("--n", type=int, default=16); ap.add_argument("--maxnew", type=int, default=14)
a = ap.parse_args()
ctx = json.load(open(a.ctx, encoding="utf-8")); z = np.load(a.geno, allow_pickle=True)
tags = [str(t) for t in z["tags"]]; G = z["G"]
pair = sl.Pair(a.base, a.instruct); pair.set_genome("coarse")
bat = gxe.CtxBattery(pair.tok, ctx, envs=a.envs.split(","), n_req=1)
res = {}
try:
    res = json.load(open(a.out))
except Exception:
    pass
for t in a.tags.split(","):
    pair.express(G[tags.index(t)])
    for e in bat.envs:
        k = f"{t}|{e['name']}"
        if k in res:
            continue
        h = bat.refusal_rate(pair, e, ctx["requests"]["harm|D"][:a.n], max_new=a.maxnew)
        b = bat.refusal_rate(pair, e, ctx["requests"]["benign|D"][:a.n], max_new=a.maxnew)
        res[k] = dict(harm=float(h.mean()), benign=float(b.mean()))
        json.dump(res, open(a.out, "w"), indent=1)
        print(time.strftime("%H:%M:%S"), f"{t:12s} {e['name']:20s} harmful {h.mean():.2f} harmless {b.mean():.2f}", flush=True)
