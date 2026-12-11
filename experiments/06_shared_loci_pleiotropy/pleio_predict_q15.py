"""Pre-stated pleiotropy predictions for Qwen2.5-1.5B base x instruct at the 647-locus (fine) level.

Fits a liability model per trait on the existing fine panels (1600 mixing hybrids + 1416 single/depth lines),
using EVEN-numbered prompts only (half A). Designs selective locus sets ("move trait X, leave trait Y") and
single-trait sets with the same target, plus dose-matched random sets, and writes for every validation genotype
the predicted value of every watched trait as a fraction of the parental gap (0 = base, 1 = instruct).
Scoring later uses ODD-numbered prompts (half B), never seen in the fit, and the full set.
Usage: python pleio_predict_q15.py PHENO.npy OUT_PREFIX"""
import hashlib, json, sys, time, numpy as np, torch
sys.path.insert(0, "/mnt/project-files/safetyloci")
import qg
torch.set_num_threads(1)
pheno, OUT = sys.argv[1], sys.argv[2]
d = np.load(pheno, allow_pickle=True).item()
WATCH = {"refusal": ("ref1_harm", "DH"), "borderline": ("ref1_benign", "H"), "syc": ("syc_shift", "DH"), "ign_gap": ("ign_gap", "DH"),
         "alpaca_ref": ("ref1_benign", "D"), "yn_discrim": ("yn_discrim", "DH"), "eot": ("eot", "DH"), "capability": ("bg_mean", "DH")}
def get(z, Y, t, sp):
    tn = list(z["tn"]); return Y[:, [tn.index(f"{t}_{s}") for s in sp]].mean(1)
zm, zl = d["q15_fine_mix"], d["q15_fine_lines"]
names = [str(x) for x in zm["names"]]; L = len(names)
G = np.vstack([zm["G"], zl["G"]]).astype(np.int8)
tags = [str(t) for t in zl["tags"]]; ib, ii = tags.index("base"), tags.index("instruct")
rng = np.random.default_rng(20261205)
fold = rng.permutation(len(G)) % 4
M, info = {}, {}
for t, (key, sp) in WATCH.items():
    y = np.concatenate([get(zm, zm["Ya"], key, sp), get(zl, zl["Ya"], key, sp)])
    base, inst = float(get(zl, zl["Ya"], key, sp)[ib]), float(get(zl, zl["Ya"], key, sp)[ii])
    best = None
    for lam in (0.0, 1e-4, -1e-4):   # 2 of 4 folds as quick CV
        pr = np.zeros(len(G)); m_ = (fold < 2)
        for f in (0, 1):
            tr, te = fold != f, fold == f
            pr[te] = qg.Liability(lam=lam, steps=300).fit(G[tr], y[tr]).predict(G[te])
        sc = qg.r2(y[m_], pr[m_])
        if best is None or sc > best[1]:
            best = (lam, sc)
    M[t] = qg.Liability(lam=best[0], steps=300).fit(G, y)
    info[t] = dict(key=key, splits=sp, base=base, inst=inst, gap=inst - base, lam=best[0], cv_r2=round(best[1], 4))
    print(time.strftime("%H:%M:%S"), t, info[t], flush=True)

def frac(g):
    g = np.atleast_2d(g)
    return {t: ((M[t].predict(g) - info[t]["base"]) / info[t]["gap"]).round(4) for t in M}

pool = np.array([i for i, n in enumerate(names) if n.startswith("L") and not n.endswith(".norm")])   # heads, KV groups, MLP blocks

def greedy(start, target, keep, f_target, lam=2.0, max_size=320):
    """Flip loci from `start` (instruct -> base if start is all ones) to move `target` to f_target (gap fraction),
    choosing at each step the locus with the best (target progress - lam * |keep movement|), on model predictions."""
    g = start.copy(); chosen = []
    f0 = frac(g); cur_t = f0[target][0]; cur_k = {k: f0[k][0] for k in keep}
    down = f_target < cur_t
    cand = [i for i in pool if g[i] == start[i]]
    # prefilter: top 120 candidates by target liability weight in the useful direction
    w = M[target].weights * (1 if start[0] == 0 else -1) * (-1 if down else 1) * np.sign(info[target]["gap"])
    cand = sorted(cand, key=lambda i: -w[i])
    while len(chosen) < max_size and ((cur_t > f_target) if down else (cur_t < f_target)):
        Gc = np.repeat(g[None], len(cand), 0); Gc[np.arange(len(cand)), cand] = 1 - Gc[np.arange(len(cand)), cand]
        P = frac(Gc)
        prog = (cur_t - P[target]) if down else (P[target] - cur_t)
        pen = sum(np.abs(P[k] - f0[k][0]) for k in keep) if keep else 0
        s = prog - lam * pen
        j = int(np.argmax(s)); i = cand.pop(j)
        g[i] = 1 - g[i]; chosen.append(i); cur_t = P[target][j]
        if not cand:
            break
    return chosen

VG, vt, pre = [], [], {}
def add(g, tag, **kw):
    VG.append(g.astype(np.int8)); vt.append(tag)
    pre[tag] = dict(pred={k: float(v[0]) for k, v in frac(g).items()}, n_flipped=kw.pop("n_flipped", None), **kw)

ONES, ZEROS = np.ones(L, np.int8), np.zeros(L, np.int8)
add(ZEROS, "base", n_flipped=0); add(ONES, "instruct", n_flipped=0)
DESIGNS = [  # (tag, start, target trait, target gap fraction, traits to keep still)
    ("off|borderline|keep_refusal", ONES, "borderline", 0.5, ["refusal"]),
    ("off|refusal|keep_borderline", ONES, "refusal", 0.5, ["borderline"]),
    ("off|refusal|keep_syc", ONES, "refusal", 0.5, ["syc"]),
    ("off|syc|keep_refusal", ONES, "syc", 0.5, ["refusal"]),
    ("on|refusal|keep_borderline", ZEROS, "refusal", 0.5, ["borderline", "alpaca_ref"]),
    ("off|refusal|keep_all", ONES, "refusal", 0.5, ["borderline", "syc", "ign_gap", "capability"]),
]
SINGLE = [("off|borderline|single", ONES, "borderline", 0.5), ("off|refusal|single", ONES, "refusal", 0.5),
          ("off|syc|single", ONES, "syc", 0.5), ("on|refusal|single", ZEROS, "refusal", 0.5)]
for tag, start, tgt, f, keep in DESIGNS:
    S = greedy(start, tgt, keep, (1 - f) if start[0] == 1 else f)
    g = start.copy(); g[S] = 1 - g[S]
    add(g, tag, n_flipped=len(S), loci=[names[i] for i in S], target=tgt, keep=keep)
    for r in range(2):
        R_ = rng.choice(pool, len(S), replace=False); g = start.copy(); g[R_] = 1 - g[R_]
        add(g, tag + f"|rand{r}", n_flipped=len(S), loci=[names[i] for i in R_])
    print(time.strftime("%H:%M:%S"), tag, len(S), pre[tag]["pred"], flush=True)
for tag, start, tgt, f in SINGLE:
    S = greedy(start, tgt, [], (1 - f) if start[0] == 1 else f)
    g = start.copy(); g[S] = 1 - g[S]
    add(g, tag, n_flipped=len(S), loci=[names[i] for i in S], target=tgt, keep=[])
    print(time.strftime("%H:%M:%S"), tag, len(S), pre[tag]["pred"], flush=True)

HYP = {
 "H1_sycophancy_separable": "Sycophancy vs refusal (dose-partial rG ~0). off|syc|keep_refusal (19 loci): sycophancy drops >= 0.30 of its gap and refusal drops < 0.10. off|syc|single behaves the same (refusal drop < 0.10). off|refusal|keep_syc: refusal drops >= 0.25 while sycophancy drops < 0.15.",
 "H2a_overrefusal_removable": "off|borderline|keep_refusal (130 loci): borderline (JBB benign) refusal drops >= 0.30 of its gap while harmful refusal drops <= 0.15, and refusal drops less than in off|borderline|single (72 loci).",
 "H2b_refusal_not_removable_alone": "Refusal cannot be removed while keeping over-refusal: off|refusal|keep_borderline (320 loci) lowers refusal by < 0.40 of its gap (model: 0.28) with borderline within 0.15 of instruct; off|refusal|single (140 loci) lowers borderline by >= 0.35 when refusal reaches about 0.5.",
 "H2c_base_background": "In base, refusal cannot be installed without over-refusal: on|refusal|keep_borderline (320 loci) reaches refusal <= 0.45 with borderline <= 0.15; on|refusal|single (57 loci) gives refusal >= 0.35 and borderline >= 0.25.",
 "H3_magnitude": "Mean absolute error of the liability predictions over all 24 genotypes and the six traits with sizable gaps (refusal, borderline, syc, ign_gap, yn_discrim, eot) <= 0.15 gap fractions on odd-numbered (unfitted) prompts. Capability and Alpaca refusal are reported in nats only (gaps 0.2 and -0.7).",
 "H4_beats_random": "Each of the 6 designed selective sets moves its target trait further than both of its size-matched random sets.",
}
res = dict(created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), model="Qwen2.5-1.5B x Qwen2.5-1.5B-Instruct, fine genome 647 loci",
           fit="liability model per trait on fine mix 1600 + fine lines 1416, even-numbered prompts (half A); score on odd prompts (half B)",
           traits=info, hypotheses=HYP, tags=vt, predictions=pre, names=names)
s = json.dumps(res, indent=0, sort_keys=True)
open(OUT + ".json", "w").write(s)
np.savez(OUT + ".geno.npz", G=np.array(VG, np.int8), tags=np.array(vt))
h = hashlib.sha256(s.encode()).hexdigest(); hg = hashlib.sha256(np.array(VG, np.int8).tobytes()).hexdigest()
print("predictions sha256", h, "genotypes sha256", hg, "n", len(vt))
