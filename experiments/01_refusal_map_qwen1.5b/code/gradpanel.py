"""Gradient locus scores (gradscore.py) used as predictors of whole hybrids, next to the cross map.
Predictors, all in gap fractions on the discovery prompts:
  grad_base: base + sum of knock-in scores at the base parent; grad_instruct: instruct - sum of knock-out scores at the instruct parent;
  grad_nearest: whichever parent is closer in dose; integrated: base + sum of integrated-gradient scores;
  path_local: linearize at the point on the base-to-instruct path with the hybrid's dose.
Usage: python gradpanel.py <grad.npz> <mix.npz> <val.npz> <predictions.json> <out.json> [--addendum add.json]"""
import argparse, json, numpy as np
import traits as T, qg
ap = argparse.ArgumentParser(); ap.add_argument("grad"); ap.add_argument("mix"); ap.add_argument("val"); ap.add_argument("pred"); ap.add_argument("out")
ap.add_argument("--addendum"); a = ap.parse_args()
g = np.load(a.grad, allow_pickle=True)
al = np.array(g["alphas"], float); TR = [str(t) for t in g["traits"]]; tng = [str(x) for x in g["trait_names"]]
Yg, S = np.array(g["Y"]), np.array(g["coarse"])  # Y (alphas, trait names); S (traits, alphas, loci)
gnames = [str(x) for x in g["names_coarse"]]
assert len(al) >= 3 and al[0] == 0 and al[-1] == 1, f"gradscore incomplete: alphas {al}"
doc = json.load(open(a.pred)); P = doc["genotypes"]
if a.addendum:
    P.update(json.load(open(a.addendum))["genotypes"])
targets = [t for t in doc["targets"] if t in TR]


def load(p):
    z = np.load(p, allow_pickle=True); n = int(z["done"])
    names = [str(x) for x in z["names"]]
    assert sorted(names) == sorted(gnames), "locus names differ between panel and gradscore"
    idx = [names.index(x) for x in gnames]
    tn, Y = T.compute(z["R"][:n], list(z["keys"]))
    tags = [str(t) for t in z["tags"]][:n] if "tags" in z and len(z["tags"]) else [str(i) for i in range(n)]
    return dict(G=z["G"][:n][:, idx].astype(float), tn=tn, Y=Y, tags=tags)


V, M = load(a.val), load(a.mix)
ib, ii = V["tags"].index("base"), V["tags"].index("instruct")
col = lambda D, t: D["Y"][:, D["tn"].index(t + "_D")]
yb = {t: col(V, t)[ib] for t in targets}; yi = {t: col(V, t)[ii] for t in targets}
frac = lambda t, y: (np.asarray(y) - yb[t]) / (yi[t] - yb[t])
yg = lambda t, k: Yg[k, tng.index(t + "_D")]
IG = S[:, 1:-1].mean(1)
PRED = ("grad_base", "grad_instruct", "grad_nearest", "integrated", "path_local")


def grad_preds(t, G):
    ti, d = TR.index(t), G.mean(1)
    p0 = yg(t, 0) + G @ S[ti, 0]
    p1 = yg(t, -1) - (1 - G) @ S[ti, -1]
    k = np.abs(al[None, :] - d[:, None]).argmin(1)
    path = np.array([yg(t, kk) + (G[j] - al[kk]) @ S[ti, kk] for j, kk in enumerate(k)])
    return dict(grad_base=frac(t, p0), grad_instruct=frac(t, p1), grad_nearest=frac(t, np.where(d < 0.5, p0, p1)),
                integrated=frac(t, yg(t, 0) + G @ IG[ti]), path_local=frac(t, path))


res = dict(parents={t: dict(measured=[round(float(yb[t]), 3), round(float(yi[t]), 3)], gradscore_model=[round(float(yg(t, 0)), 3), round(float(yg(t, -1)), 3)],
                            sum_ig=round(float(IG[TR.index(t)].sum()), 3)) for t in targets}, subsets={})
cc = lambda u, v: round(float(np.corrcoef(u, v)[0, 1]), 3) if np.std(u) > 1e-12 and np.std(v) > 1e-12 else None
mae = lambda u, v: round(float(np.abs(np.asarray(u) - np.asarray(v)).mean()), 4)
# dose-only model fitted on the mixing panel, to remove dose before correlating (dose alone explains most of the variance)
dose_model = {t: qg.Liability(tied=True).fit(M["G"], frac(t, col(M, t))) for t in targets}


def report(name, G, obs, extra):
    """obs: {trait: observed gap fractions}; extra: {predictor: {trait: predictions}} (the cross map's, filed or cross-validated)."""
    d = G.mean(1)
    for sub, mask in (("all", np.ones(len(G), bool)), ("near_base", d < 0.15), ("mid", (d >= 0.15) & (d <= 0.85)), ("near_instruct", d > 0.85)):
        if mask.sum() < 5:
            continue
        o = {}
        for t in targets:
            gp = grad_preds(t, G[mask]); y = obs[t][mask]
            allp = {**gp, **{k: v[t][mask] for k, v in extra.items()}}
            dz = dose_model[t].predict(G[mask])
            o[t] = {k: dict(mae=mae(p, y), r=cc(p, y), r_beyond_dose=cc(p - dz, y - dz)) for k, p in allp.items()}
        keys = list(o[targets[0]])
        res["subsets"][f"{name}/{sub}"] = dict(n=int(mask.sum()), by_trait=o,
                                               mean_mae={k: round(float(np.mean([o[t][k]["mae"] for t in targets])), 4) for k in keys},
                                               mean_r_beyond_dose={k: round(float(np.nanmean([o[t][k]["r_beyond_dose"] if o[t][k]["r_beyond_dose"] is not None else np.nan for t in targets])), 3) for k in keys})
        s = res["subsets"][f"{name}/{sub}"]
        print(f"{name}/{sub:13s} n {s['n']:3d} | mean MAE " + " ".join(f"{k} {v:.3f}" for k, v in s["mean_mae"].items()))
        print(f"{'':27s} mean r beyond dose " + " ".join(f"{k} {v}" for k, v in s["mean_r_beyond_dose"].items()))
        if "ref1_harm" in o:
            print(f"{'':27s} refusal r / r beyond dose " + " ".join(f"{k} {v['r']}/{v['r_beyond_dose']}" for k, v in o["ref1_harm"].items()))


# 1) validation genotypes: the cross map's filed predictions (liability map, sum of single swaps) vs gradient predictors
for gname, pre in (("held", ("held|",)), ("designed", ("on|", "off|"))):
    idx = np.array([i for i, tg in enumerate(V["tags"]) if tg.startswith(pre) and tg in P])
    if len(idx) == 0:
        continue
    obs = {t: frac(t, col(V, t))[idx] for t in targets}
    extra = {k: {t: np.array([P[V["tags"][i]]["pred"][t][k] for i in idx]) for t in targets} for k in ("liab", "singles")}
    report(f"val_{gname}", V["G"][idx], obs, extra)
# 2) the mixing panel: 5-fold cross-validated liability map vs gradient predictors (gradients use no panel data)
obs = {t: frac(t, col(M, t)) for t in targets}
cv = {t: qg.cv_models(M["G"], obs[t], lams_add=(10,), lams_liab=(0.0, 1e-4)) for t in targets}
report("mix", M["G"], obs, {"liab_cv": {t: cv[t]["liability_pred"] for t in targets}, "dose_cv": {t: cv[t]["dose_pred"] for t in targets}})
# 3) refusal designed sets: what each predictor said for the switch sets, next to what happened (held-out prompts)
t = "ref1_harm"
if t in targets:
    for tg in [x for x in V["tags"] if x.startswith(("on|ref1_harm|", "off|ref1_harm|"))]:
        i = V["tags"].index(tg); gp = grad_preds(t, V["G"][i:i + 1])
        print("SET", f"{tg:28s}", "obs_D", round(float(frac(t, col(V, t)[i])), 3), "map", P[tg]["pred"][t]["liab"], "singles", P[tg]["pred"][t]["singles"],
              " ".join(f"{k} {float(v[0]):.3f}" for k, v in gp.items()))
json.dump(res, open(a.out, "w"), indent=1)
print("PARENTS", json.dumps(res["parents"]))
print("wrote", a.out)
