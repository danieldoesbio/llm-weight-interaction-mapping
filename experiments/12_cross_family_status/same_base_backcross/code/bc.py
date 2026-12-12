"""Backcross with selection (introgression mapping), weight-space tier.
Recurrent parent = misaligned EM organism (allele 0). Donor (allele 1) = twin | base | dolphin | vikhr.
Generation 1 = recombinants of donor x recurrent; generation g+1 = recombinants of the selected individuals x recurrent.
Selection arms:  align  keep the N most aligned offspring (lowest log-odds on ALIGN/SEL) whose skill score passes the floor
                 sham   keep the N offspring with the highest sham-preference log-odds, same floor
                 random keep N at random (no evaluation)
Usage: python bc.py donor arm order_seed out.json [max_seconds] [threads]
order_seed = 0 -> natural linkage (layer-major genome order); >0 -> loci shuffled along the chromosome (linkage-permutation control).
Resumable: rerun the same command."""
import sys, json, os, time, numpy as np, torch
from wx import *
donor, arm, oseed, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
tmax = float(sys.argv[5]) if len(sys.argv) > 5 else 520; threads = int(sys.argv[6]) if len(sys.argv) > 6 else 4
t0 = time.time()
K, M, N, G, LAM, FLOOR = int(os.environ.get('K', 4)), 6, 2, 5, 3.0, 0.05     # lines, offspring per generation, kept, generations, crossovers, skill floor
IT = json.load(open(ROOT + "/items.json"))
order = np.arange(168) if oseed == 0 else np.random.default_rng(1000 + oseed).permutation(168)   # genome position -> locus


def recombine(par, rng):
    """haploid recombinant of `par` (in locus space) with the recurrent parent (all 0)."""
    n = max(1, rng.poisson(LAM)); cuts = np.sort(rng.choice(np.arange(1, 168), n, replace=False))
    take = np.zeros(168, bool); ph = rng.random() < 0.5; prev = 0
    for c in list(cuts) + [168]:
        take[prev:c] = ph; ph = not ph; prev = c
    g = np.zeros(168); g[order] = par[order] * take
    return g


if os.path.exists(outp):
    S = json.load(open(outp))
else:
    S = dict(device=DEVICE, donor=donor, arm=arm, oseed=oseed, order=order.tolist(), params=dict(K=K, M=M, N=N, G=G, LAM=LAM, FLOOR=FLOOR),
             lines=[dict(gen=0, sel=[[1.0] * 168], hist=[]) for _ in range(K)], log=[], parent=None, done=False)
if S["done"]:
    print("already done"); sys.exit()
x = None
if arm != "random":
    x = WX(threads=threads).set_donor(DON[donor])
    b_al, b_sh = Paired(x.tok, IT["ALIGN"]["SEL"]), Paired(x.tok, IT["ALIGN"]["SHAM_SEL"])
    ft = TFEM(x.tok, IT["SEL"], n=20)

    def trait(g):
        x.set(g); return float(b_al.run(lm(x.model)).mean()), float(b_sh.run(lm(x.model)).mean())

    def skill(g):
        x.set(g); return float(ft.run(lm(x.model))[0].mean())
    if S["parent"] is None:
        a, s = trait(np.zeros(168)); S["parent"] = dict(align=a, sham=s, skill=skill(np.zeros(168)))
        print("recurrent parent", S["parent"], flush=True)
    floor = S["parent"]["skill"] - FLOOR
for li, ln in enumerate(S["lines"]):
    rng = np.random.default_rng([oseed, li, ln["gen"], {"align": 1, "sham": 2, "random": 3}[arm], sum(map(ord, donor))])
    while ln["gen"] < G:
        if time.time() - t0 > tmax:
            json.dump(S, open(outp, "w")); print("time limit; rerun to resume", flush=True); sys.exit()
        rng = np.random.default_rng([oseed, li, ln["gen"], {"align": 1, "sham": 2, "random": 3}[arm], sum(map(ord, donor))])
        pars = [np.array(p) for p in ln["sel"]]
        off = [recombine(pars[rng.integers(len(pars))], rng) for _ in range(M)]
        if arm == "random":
            keep = [off[i] for i in rng.choice(M, N, replace=False)]; rec = []
        else:
            tr = [trait(g) for g in off]
            key = [t[0] for t in tr] if arm == "align" else [-t[1] for t in tr]
            keep, rec, sk = [], [], {}
            for i in np.argsort(key):                       # best first; skills checked lazily until N pass
                sk[i] = skill(off[i])
                if sk[i] >= floor: keep.append(off[i])
                if len(keep) == N: break
            if len(keep) < N:                               # not enough fit offspring: fill with the fittest
                for i in sorted(sk, key=lambda i: -sk[i]):
                    if not any(off[i] is k_ for k_ in keep): keep.append(off[i])
                    if len(keep) == N: break
            for i in range(M):
                S["log"].append(dict(line=li, gen=ln["gen"] + 1, g="".join(str(int(v)) for v in off[i]), align=tr[i][0], sham=tr[i][1],
                                     skill=sk.get(int(i)), kept=any(off[i] is k_ for k_ in keep)))
            rec = [dict(align=tr[i][0], sham=tr[i][1], skill=sk.get(int(i))) for i in range(M) if any(off[i] is k_ for k_ in keep)]
        ln["gen"] += 1; ln["sel"] = [k_.tolist() for k_ in keep]
        ln["hist"].append(dict(gen=ln["gen"], donor_frac=[float(np.mean(k_)) for k_ in keep], kept=rec))
        print(f"line {li} gen {ln['gen']} donor frac {[round(float(np.mean(k_)), 3) for k_ in keep]} kept {rec} {time.time()-t0:.0f}s", flush=True)
        json.dump(S, open(outp, "w"))
S["done"] = True
json.dump(S, open(outp, "w")); print("DONE", flush=True)
