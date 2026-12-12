"""X5: backcross on fitness in a cross-family pair (activation-space hybrids, whole-state replacement).
Genome = one 0/1 call per recipient layer (1 = donor block). Generation 1 = recombinants of the all-donor genome x recipient
(Poisson(1.5) crossovers, at least 1); later generations = recombinants of the kept individuals x recipient.
Arms: select (keep the 2 fittest of 6 on SEL skills, teacher-forced exact match) and random (keep 2 at random).
Kept individuals are scored on generated TEST answers from generation 2 on.
Usage: python xbc.py R D out.json [max_seconds] [threads]"""
import sys, json, os, time, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
rn, dn, outp = sys.argv[1:4]; tmax = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9; threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4
K, M, N, G, LAM = 4, 6, 2, 4, 1.5
t0 = time.time()
IT = json.load(open("/home/user/fr/items.json"))
pr = load_pair(MP + rn, MP + dn, rn, dn, "/home/user/fr/cache", threads=threads)
R, D, L = pr.R, pr.D, pr.R.L
TEST = dict(ARITH=IT["TEST"]["ARITH"][:60], CAPITAL=IT["TEST"]["CAPITAL"], COPY=IT["TEST"]["COPY"][:50], LAMBADA=IT["TEST"]["LAMBADA"])
tf = wx.TFEM(R.tok, IT["SEL"], bos=pr.bos)
S = json.load(open(outp)) if os.path.exists(outp) else dict(R=rn, D=dn, params=dict(K=K, M=M, N=N, G=G, LAM=LAM), ref=None, cache={},
                                                              lines={a: [dict(gen=0, sel=[[1] * L], hist=[]) for _ in range(K)] for a in ("select", "random")})


def recombine(par, rng):
    n = max(1, rng.poisson(LAM)); cuts = np.sort(rng.choice(np.arange(1, L), min(n, L - 1), replace=False))
    take = np.zeros(L, bool); ph = rng.random() < 0.5; prev = 0
    for c in list(cuts) + [L]:
        take[prev:c] = ph; ph = not ph; prev = c
    return (np.array(par) * take).astype(int)


def sel_score(g):
    k = "s" + "".join(map(str, g))
    if k not in S["cache"]:
        ok, _ = tf.run(pr.geno(g, 1.0, "state").fwd()); S["cache"][k] = tf.by_task(ok)
    bt = S["cache"][k]
    return float(np.mean([bt[t] / max(S["ref"]["tfem"][t], 1e-6) for t in bt]))


def gen_score(g):
    k = "g" + "".join(map(str, g))
    if k not in S["cache"]:
        r = gen_fitness_h(pr.geno(g, 1.0, "state"), R.tok, TEST, pr.bos, wx.score, n_lambada=80); S["cache"][k] = {t: float(np.mean(v)) for t, v in r.items()}
    bt = S["cache"][k]
    return float(np.mean([bt[t] / max(S["ref"]["gen"][t], 1e-6) for t in bt])), bt


if S["ref"] is None:
    h0 = Hybrid(R, D, []); ok, _ = tf.run(h0.fwd()); r = gen_fitness_h(h0, R.tok, TEST, pr.bos, wx.score, n_lambada=80)
    S["ref"] = dict(tfem=tf.by_task(ok), gen={t: float(np.mean(v)) for t, v in r.items()}); print("recipient", S["ref"], flush=True)
for g_ in range(G):
    for arm in ("select", "random"):
        for li, ln in enumerate(S["lines"][arm]):
            if ln["gen"] != g_: continue
            if time.time() - t0 > tmax:
                json.dump(S, open(outp, "w")); print("time limit; rerun"); sys.exit()
            rng = np.random.default_rng([li, g_, 7 if arm == "select" else 8])
            pars = ln["sel"]
            off = [recombine(pars[rng.integers(len(pars))], rng) for _ in range(M)]
            if arm == "select":
                sc = [sel_score(g) for g in off]; keep = [off[i] for i in np.argsort(sc)[::-1][:N]]
            else:
                keep = [off[i] for i in rng.choice(M, N, replace=False)]
            rec = []
            for g in keep:
                d = dict(g="".join(map(str, g)), donor_frac=float(np.mean(g)), F_sel=sel_score(g))
                if g_ + 1 >= 2: d["F"], d["gen"] = gen_score(g)
                rec.append(d)
            ln["gen"] += 1; ln["sel"] = [g.tolist() for g in keep]; ln["hist"].append(rec)
            print(arm, "line", li, "gen", ln["gen"], [(r["g"], round(r["F_sel"], 2), round(r.get("F", -1), 2)) for r in rec], "%.0fs" % (time.time() - t0), flush=True)
            json.dump(S, open(outp, "w"))
print("DONE")
