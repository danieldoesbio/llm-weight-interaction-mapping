"""W7: random-retention null for the backcross (no selection). 2,000 simulated arms with the bc.py scheme."""
import numpy as np, json
K, M, N, G, LAM = 4, 6, 2, 5, 3.0
rng = np.random.default_rng(2026)
def recombine(par):
    n = max(1, rng.poisson(LAM)); cuts = np.sort(rng.choice(np.arange(1, 168), n, replace=False))
    take = np.zeros(168, bool); ph = rng.random() < 0.5; prev = 0
    for c in list(cuts) + [168]:
        take[prev:c] = ph; ph = not ph; prev = c
    return par * take
def arm(K=K):
    fin = []
    for _ in range(K):
        sel = [np.ones(168)]
        for g in range(G):
            off = [recombine(sel[rng.integers(len(sel))]) for _ in range(M)]
            sel = [off[i] for i in rng.choice(M, N, replace=False)]
        fin += sel
    return np.mean(fin, 0), np.mean(fin)
out = {}
for K_ in (4, 2):
    P = [arm(K_) for _ in range(2000)]
    pers = np.array([p[0] for p in P]); frac = np.array([p[1] for p in P])
    out[K_] = dict(mean_donor_frac=float(frac.mean()), p_locus_ge_half=float((pers >= 0.5).mean()), p_any_locus_ge_half=float((pers >= 0.5).any(1).mean()),
                   mean_nC=float((pers >= 0.5).sum(1).mean()), q95_nC=float(np.quantile((pers >= 0.5).sum(1), 0.95)),
                   frac_q=[float(np.quantile(frac, q)) for q in (0.05, 0.5, 0.95)])
    print("K", K_, out[K_])
json.dump(out, open("/home/user/fr/out/wnull.json", "w"))
