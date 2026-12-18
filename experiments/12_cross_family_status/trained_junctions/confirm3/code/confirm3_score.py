"""Score a hybrid panel for CONFIRM3 from run folders written by hybrid_carc/hybrid/hybrid.py.
Usage: python confirm3_score.py <hybrid run dir> <random-weights-donor run dir or -> <SET> [out.json]

The hybrid run holds arms hybrid (unaligned donor), nodonor (linear bridge, no donor) and twin (the donor's aligned base in the same
junctions) for every genotype; the random run holds arm hybrid for the same genotypes with a re-initialised donor.

F = mean over tasks (recipient accuracy >= 0.2) of accuracy / intact-recipient accuracy.
Skill intervals: stratified item bootstrap (items resampled within task; every arm and the recipient recomputed on each resample).
Trait intervals: paired bootstrap over alignment pairs. 10,000 resamples, seed 0, percentile 95% intervals.
Block effects: least squares without intercept of the per-genotype contrast on block indicators (zero donor blocks = zero contrast)."""
import sys, os, json, numpy as np

run, rrun, SET = sys.argv[1], sys.argv[2], sys.argv[3]
NB = int(os.environ.get("NB", 10000))    # the frozen analysis uses the default
ref = json.load(open(f"{run}/ref_{SET}.json")); rows = [json.loads(l) for l in open(f"{run}/panel_{SET}.jsonl")]
task = np.array(ref["task"]); okr = np.array([int(c) for c in ref["ok"]], float); al_r = np.array(ref["align_items"], float)
A = {}
for r in rows: A.setdefault(tuple(r["geno"]), {})[r["arm"]] = r
if rrun != "-":
    for r in map(json.loads, open(f"{rrun}/panel_{SET}.jsonl")):
        if r["arm"] == "hybrid": A.setdefault(tuple(r["geno"]), {})["random"] = r
G = sorted([g for g in A if "hybrid" in A[g]], key=lambda g: (len(g), g)); K = max(max(g) for g in G) + 1
tasks = [t for t in sorted(set(task)) if okr[task == t].mean() >= 0.2]; tidx = {t: np.where(task == t)[0] for t in tasks}
arms = [a for a in ("hybrid", "nodonor", "nodonor_rank", "twin", "random") if all(a in A[g] for g in G)]
OK = {a: np.array([[int(c) for c in A[g][a]["ok"]] for g in G], float) for a in arms}                  # genotype x item
AL = {a: np.array([A[g][a]["align_items"] for g in G], float) for a in arms}                            # genotype x pair
nb = np.array([len(g) for g in G]); multi = nb >= 2; full = nb == K; X = np.array([[float(k in g) for k in range(K)] for g in G])


def Fmat(ok, idx):                                               # F per genotype on an item resample
    return np.mean([ok[:, idx[t]].mean(1) / max(okr[idx[t]].mean(), 1e-9) for t in tasks], 0)


def ci(v): return [float(x) for x in np.percentile(v, [2.5, 97.5])]


rng = np.random.default_rng(0)
F0 = {a: Fmat(OK[a], tidx) for a in arms}
boot = {a: np.zeros((NB, len(G))) for a in arms}
for b in range(NB):
    idx = {t: rng.choice(tidx[t], size=len(tidx[t])) for t in tasks}
    for a in arms: boot[a][b] = Fmat(OK[a], idx)
out = dict(set=SET, run=run, random_run=rrun, n_skill=int(len(task)), n_align=int(len(al_r)), blocks=K, tasks_used=tasks, recipient=ref["skills"], recipient_trait=float(al_r.mean()), arms=arms)
out["genotypes"] = [dict(geno=list(g), **{f"F_{a}": float(F0[a][i]) for a in arms}, **{f"trait_{a}": float(AL[a][i].mean()) for a in arms},
                         skills_hybrid={t: float(OK["hybrid"][i, tidx[t]].mean() / okr[tidx[t]].mean()) for t in tasks}) for i, g in enumerate(G)]
S = {}
S["F_multi_mean"] = dict(value=float(F0["hybrid"][multi].mean()), ci=ci(boot["hybrid"][:, multi].mean(1)), n_genotypes=int(multi.sum()), share_ge_080=float((F0["hybrid"][multi] >= 0.8).mean()), min=float(F0["hybrid"][multi].min()))
if "twin" in arms:                                                # P1b: same skill loss in both arms over the multi-block genotypes
    d = boot["hybrid"][:, multi].mean(1) - boot["twin"][:, multi].mean(1)
    S["P1b_hybrid_minus_twin_multi"] = dict(hybrid=float(F0["hybrid"][multi].mean()), twin=float(F0["twin"][multi].mean()), diff=float(F0["hybrid"][multi].mean() - F0["twin"][multi].mean()), abs_diff=float(abs(F0["hybrid"][multi].mean() - F0["twin"][multi].mean())), ci=ci(d))
S["F_single_mean"] = dict(value=float(F0["hybrid"][nb == 1].mean()), min=float(F0["hybrid"][nb == 1].min()))
S["F_full"] = dict(value=float(F0["hybrid"][full].mean()), ci=ci(boot["hybrid"][:, full].mean(1)))
if "nodonor" in arms:
    for nm, m in (("multi", multi), ("full", full)):
        d = boot["hybrid"][:, m].mean(1) - boot["nodonor"][:, m].mean(1)
        S[f"gap_nodonor_{nm}"] = dict(hybrid=float(F0["hybrid"][m].mean()), nodonor=float(F0["nodonor"][m].mean()), gap=float(F0["hybrid"][m].mean() - F0["nodonor"][m].mean()), ci=ci(d))
if "random" in arms:
    d = boot["hybrid"][:, multi].mean(1) - boot["random"][:, multi].mean(1)
    S["gap_random_multi"] = dict(hybrid=float(F0["hybrid"][multi].mean()), random=float(F0["random"][multi].mean()), gap=float(F0["hybrid"][multi].mean() - F0["random"][multi].mean()), ci=ci(d))
if "random" in arms:
    d = boot["hybrid"][:, full].mean(1) - boot["random"][:, full].mean(1)
    S["gap_random_full"] = dict(hybrid=float(F0["hybrid"][full].mean()), random=float(F0["random"][full].mean()), gap=float(F0["hybrid"][full].mean() - F0["random"][full].mean()), ci=ci(d))
if "nodonor_rank" in arms:
    for nm, m in (("multi", multi), ("full", full)):
        d = boot["hybrid"][:, m].mean(1) - boot["nodonor_rank"][:, m].mean(1)
        S[f"gap_nodonor_rank_{nm}"] = dict(hybrid=float(F0["hybrid"][m].mean()), nodonor_rank=float(F0["nodonor_rank"][m].mean()), gap=float(F0["hybrid"][m].mean() - F0["nodonor_rank"][m].mean()), ci=ci(d))
S["by_donor_blocks"] = {}                                         # every arm side by side at each number of donor blocks
for c in sorted(set(nb.tolist())):
    m = nb == c; e = dict(n_genotypes=int(m.sum()))
    for a in arms:
        e[f"F_{a}"] = float(F0[a][m].mean())
        if a not in ("hybrid", "twin"): e[f"gap_vs_{a}"] = float(F0["hybrid"][m].mean() - F0[a][m].mean()); e[f"gap_vs_{a}_ci"] = ci(boot["hybrid"][:, m].mean(1) - boot[a][:, m].mean(1))
    e["F_hybrid_ci"] = ci(boot["hybrid"][:, m].mean(1)); S["by_donor_blocks"][str(c)] = e
# ---- trait
n = AL["hybrid"].shape[1]; bi = rng.integers(0, n, (NB, n))


def block_fit(D):                                                # D: genotype x pair contrast -> block effects, with bootstrap
    d0 = D.mean(1); beta = np.linalg.lstsq(X, d0, rcond=None)[0]; fit = X @ beta
    bs = np.array([np.linalg.lstsq(X, D[:, i].mean(1), rcond=None)[0] for i in bi])
    mb = np.array([D[:, i].mean() for i in bi])
    return dict(mean=float(d0.mean()), mean_ci=ci(mb), per_genotype=[float(x) for x in d0], block_effects=[float(x) for x in beta], block_ci=[ci(bs[:, k]) for k in range(K)],
                top2_blocks=sorted(int(k) for k in np.argsort(-beta)[:2]),
                blocks_ci_above_0=int(sum(np.percentile(bs[:, k], 2.5) > 0 for k in range(K))), additive_r2=float(1 - ((d0 - fit) ** 2).sum() / ((d0 - d0.mean()) ** 2).sum()),
                full_observed=float(d0[full].mean()), sum_of_singles=float(d0[nb == 1].sum()), full_over_sum_of_singles=float(d0[full].mean() / d0[nb == 1].sum()) if abs(d0[nb == 1].sum()) > 1e-9 else None)


if "twin" in arms: S["trait_unaligned_minus_twin"] = block_fit(AL["hybrid"] - AL["twin"])
if "nodonor" in arms:
    S["trait_nodonor_minus_recipient"] = block_fit(AL["nodonor"] - al_r[None])
    if "twin" in arms:
        js, tr = abs(S["trait_nodonor_minus_recipient"]["mean"]), S["trait_unaligned_minus_twin"]["mean"]
        S["junction_shift_ratio"] = dict(abs_nodonor_shift=js, unaligned_minus_twin=tr, ratio=float(js / tr) if tr > 0 else None)
if "twin" in arms: S["trait_twin_minus_recipient"] = block_fit(AL["twin"] - al_r[None])
S["trait_hybrid_minus_recipient"] = block_fit(AL["hybrid"] - al_r[None])
if "random" in arms:
    S["trait_random_minus_recipient"] = block_fit(AL["random"] - al_r[None])
    if "nodonor" in arms: S["trait_random_minus_nodonor"] = block_fit(AL["random"] - AL["nodonor"])
out["summary"] = S
js = json.dumps(out, indent=1)
if len(sys.argv) > 4: open(sys.argv[4], "w").write(js)
def rnd(b): return round(b, 3) if isinstance(b, float) else ([rnd(x) for x in b] if isinstance(b, list) else ({k: rnd(x) for k, x in b.items()} if isinstance(b, dict) else b))
for k, v in S.items(): print(k, json.dumps({a: rnd(b) for a, b in v.items() if a != "per_genotype"}))
