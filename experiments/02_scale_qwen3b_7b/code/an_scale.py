"""Scale-bench analysis, identical for every model size (pre-registered; hash filed with the predictions).
usage: python an_scale.py --lines L.npz --mix M.npz --held H.npz [--held_prefix held|] --ig IG.npz --out OUT.json [--reps 5]
Trait of record: ref1_harm (refusal first-token logit on harmful prompts). Maps are fit on DISCOVERY prompts (_D) of the
mixing panel; held-out hybrids are scored on HELD-OUT prompts (_H, primary) and _D. All predictions in gap-fraction units
(0 = base parent, 1 = instruct parent, parents from the lines panel).
Outputs: parents; architecture (n_eff, n50, n80, shares) for refusal and contrast traits; held-out prediction by dose band for
dose_only, cross_liab, cross_additive, singles_nearest, singles_from_base, grad_nearest, ig_linear; learning curve (N needed for
the cross map to beat dose-only); IG vs cross rank agreement."""
import argparse, json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qg, xs
torch.set_num_threads(int(os.environ.get("NT", 2)))
ap = argparse.ArgumentParser()
for k in ("lines", "mix", "held", "ig", "out"): ap.add_argument("--" + k)
ap.add_argument("--held_prefix", default=""); ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--Ns", default="25,50,100,200,300,400,500,600"); ap.add_argument("--skip_curve", action="store_true")
a = ap.parse_args()
LAMS = (0.0, 1e-6, 1e-4, -1e-4, -1e-3); LAMS_FAST = (1e-6, -1e-4, -1e-3)


def load(p, prefix=""):
    z = np.load(p, allow_pickle=True); n = int(z["done"]); tn, Y = xs.scale_traits(z["R"][:n], [str(k) for k in z["keys"]])
    tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [f"row{i}" for i in range(n)]
    keep = [i for i, t in enumerate(tags) if t.startswith(prefix)] if prefix else list(range(n))
    return dict(G=z["G"][:n][keep].astype(float), tn=tn, Y=Y[keep], tags=[tags[i] for i in keep], names=[str(x) for x in z["names"]],
                layer=np.array(z["layer"]), kind=np.array([str(k) for k in z["kind"]]))


Ln, M, Hd = load(a.lines), load(a.mix), load(a.held, a.held_prefix)
names = Ln["names"]; assert M["names"] == names == Hd["names"]
Lc = len(names); layer, kind = Ln["layer"], Ln["kind"]; nl = int(layer.max())
seg = np.array(["emb" if l < 0 else "early" if l < nl / 3 else "mid" if l < 2 * nl / 3 else "late" for l in layer])
col = lambda D, t: D["Y"][:, D["tn"].index(t)]
par = lambda t: (col(Ln, t)[Ln["tags"].index("base")], col(Ln, t)[Ln["tags"].index("instruct")])
rd = lambda v, k=4: None if v is None else round(float(v), k)
cc = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-12 and np.std(y) > 1e-12 else None
rk = lambda v: np.argsort(np.argsort(v))
res = dict(L=Lc, n_layers=nl, N_mix=len(M["G"]), N_held=len(Hd["G"]), parents={}, arch={}, held={}, curve={})
for t in ("ref1_harm", "ref1_benign", "ref1_gap", "eot", "ign1_fict", "ign_gap", "chat_answer", "lm_wiki"):
    for sp in ("D", "H"):
        b, i = par(f"{t}_{sp}"); res["parents"][f"{t}_{sp}"] = dict(base=rd(b), instruct=rd(i))


def cv_lam(G, y, lams, k=5, seed=0):
    fold = np.random.default_rng(seed).permutation(len(y)) % k; sc = {}
    for l in lams:
        p = np.zeros(len(y))
        for f in range(k):
            tr, te = fold != f, fold == f
            p[te] = qg.Liability(lam=l).fit(G[tr], y[tr]).predict(G[te])
        sc[l] = qg.r2(y, p)
    return max(sc, key=sc.get), sc


# ---------------------------------------------------------------- architecture
ki_i = np.array([Ln["tags"].index(f"ki|{n}") for n in names]); ko_i = np.array([Ln["tags"].index(f"ko|{n}") for n in names])
models = {}
for t in ("ref1_harm", "eot", "ign1_fict", "ref1_gap"):
    tD = f"{t}_D"; b, i = par(tD); gap = i - b
    y = (col(M, tD) - b) / gap
    lam, sc = cv_lam(M["G"], y, LAMS)
    mod = qg.Liability(lam=lam).fit(M["G"], y); w = mod.weights; aw = np.abs(w); models[t] = (mod, lam)
    ki = (col(Ln, tD)[ki_i] - b) / gap; ko = (i - col(Ln, tD)[ko_i]) / gap   # knock-out effect = loss of gap fraction
    top = np.argsort(-aw)[:10]
    res["arch"][t] = dict(gap=rd(gap), lam=lam, cv_r2={str(k): rd(v) for k, v in sc.items()},
                          n_eff=rd(qg.effective_loci(w), 2), n_eff_frac=rd(qg.effective_loci(w) / Lc), n50=qg.n_for_fraction(w, .5),
                          n80=qg.n_for_fraction(w, .8), n50_frac=rd(qg.n_for_fraction(w, .5) / Lc), n80_frac=rd(qg.n_for_fraction(w, .8) / Lc),
                          frac_positive=rd((w > 0).mean(), 3),
                          share_kind={k: rd(aw[kind == k].sum() / aw.sum()) for k in sorted(set(kind))},
                          share_depth={k: rd(aw[seg == k].sum() / aw.sum()) for k in ("emb", "early", "mid", "late")},
                          top=[(names[j], rd(w[j] / aw.sum())) for j in top],
                          singles=dict(n_eff_ki=rd(qg.effective_loci(ki), 2), n_eff_ko=rd(qg.effective_loci(ko), 2), sum_ki=rd(ki.sum()),
                                       sum_ko=rd(ko.sum()), r_ki_ko=rd(cc(ki, ko)), spearman_ki_w=rd(cc(rk(ki), rk(w))), spearman_ko_w=rd(cc(rk(ko), rk(w)))),
                          weights=[rd(x, 6) for x in w])

# ---------------------------------------------------------------- held-out hybrid prediction (refusal)
ig = np.load(a.ig, allow_pickle=True); ign = [str(x) for x in ig["names"]]; gi = [ign.index(n) for n in names]
mids = sorted(k for k in ig.files if k.startswith("a") and k not in ("a0.0000", "a1.0000"))
IG = np.mean([ig[k] for k in mids], 0)[gi]; G0, G1 = ig["a0.0000"][gi], ig["a1.0000"][gi]
gap_ig = float(ig["y1.0000"] - ig["y0.0000"])
res["ig"] = dict(n_alphas=len(mids), y0=rd(ig["y0.0000"]), y1=rd(ig["y1.0000"]), gap=rd(gap_ig), ig_sum=rd(IG.sum()),
                 completeness=rd(IG.sum() / gap_ig), spearman_ig_cross=rd(cc(rk(IG), rk(res_w := np.array(res["arch"]["ref1_harm"]["weights"])))),
                 spearman_g0_cross=rd(cc(rk(G0), rk(res_w))), spearman_ig_ki=None,
                 top16_overlap_ig_cross=rd(len(set(np.argsort(-IG)[:16]) & set(np.argsort(-res_w)[:16])) / 16, 3))
tD = "ref1_harm_D"; bD, iD = par(tD); gapD = iD - bD
yM = (col(M, tD) - bD) / gapD
ki = (col(Ln, tD)[ki_i] - bD) / gapD; ko = (col(Ln, tD)[ko_i] - iD) / gapD
res["ig"]["spearman_ig_ki"] = rd(cc(rk(IG), rk(ki)))
Gh = Hd["G"]; dose = Gh.mean(1)
bands = {"all": dose >= 0, "near_base": dose < 0.15, "mid": (dose >= 0.15) & (dose <= 0.85), "near_instruct": dose > 0.85}
dm = qg.Liability(tied=True).fit(M["G"], yM); pdose = dm.predict(Gh)
lam = models["ref1_harm"][1]
lam_add, best = None, -1e9
fold = np.random.default_rng(0).permutation(len(yM)) % 5
for l in (1, 3, 10, 30, 100):
    p = np.zeros(len(yM))
    for f in range(5):
        b0, bb = qg.ridge_fit(M["G"][fold != f], yM[fold != f], l); p[fold == f] = b0 + M["G"][fold == f] @ bb
    if qg.r2(yM, p) > best: best, lam_add = qg.r2(yM, p), l
b0, bb = qg.ridge_fit(M["G"], yM, lam_add)
pred = {"dose_only": pdose, "cross_liab": models["ref1_harm"][0].predict(Gh), "cross_additive": b0 + Gh @ bb,
        "singles_from_base": Gh @ ki, "singles_nearest": np.where(dose < 0.5, Gh @ ki, 1 + (1 - Gh) @ ko),
        "grad_nearest": np.where(dose < 0.5, Gh @ G0 / gap_ig, 1 + ((1 - Gh) @ (-G1)) / gap_ig), "ig_linear": Gh @ IG / gap_ig}
for sp in ("H", "D"):
    t = f"ref1_harm_{sp}"; b, i = par(t); obs = (col(Hd, t) - b) / (i - b); out = {}
    for bn, m in bands.items():
        out[bn] = {"n": int(m.sum()), "obs_sd": rd(obs[m].std())}
        for k, p in pred.items():
            out[bn][k] = dict(mae=rd(np.abs(p[m] - obs[m]).mean()), r=rd(cc(p[m], obs[m]), 3),
                              r_beyond_dose=None if k == "dose_only" else rd(cc(p[m] - pdose[m], obs[m] - pdose[m]), 3))
        o = out[bn]; out[bn]["edge_vs_dose"] = rd((o["dose_only"]["mae"] - o["cross_liab"]["mae"]) / o["dose_only"]["mae"], 3)
    res["held"][t] = out
for bn in bands:
    o = res["held"]["ref1_harm_H"][bn]
    print(f"held H {bn:13s} n {o['n']:3d} " + " ".join(f"{k} {v['mae']:.3f}" for k, v in o.items() if isinstance(v, dict)) + f" edge {o['edge_vs_dose']}")

# ---------------------------------------------------------------- learning curve: N needed to beat dose-only
if not a.skip_curve:
    t = "ref1_harm_H"; b, i = par(t); obs = (col(Hd, t) - b) / (i - b); mid = bands["mid"]
    Ns = [n for n in map(int, a.Ns.split(",")) if n <= len(yM)]
    for n in Ns:
        rows = []
        for r in range(a.reps):
            idx = np.random.default_rng(1000 + r).choice(len(yM), n, replace=False) if n < len(yM) else np.arange(len(yM))
            Gs, ys = M["G"][idx], yM[idx]
            pd_ = qg.Liability(tied=True).fit(Gs, ys).predict(Gh)
            l, _ = cv_lam(Gs, ys, LAMS_FAST, k=3, seed=r)
            pc = qg.Liability(lam=l).fit(Gs, ys).predict(Gh)
            rows.append(dict(dose_mid=float(np.abs(pd_[mid] - obs[mid]).mean()), cross_mid=float(np.abs(pc[mid] - obs[mid]).mean()),
                             dose_all=float(np.abs(pd_ - obs).mean()), cross_all=float(np.abs(pc - obs).mean())))
            if n == len(yM): break
        agg = {k: rd(np.mean([q[k] for q in rows])) for k in rows[0]}
        agg["wins_mid"] = int(sum(q["cross_mid"] < q["dose_mid"] for q in rows)); agg["reps"] = len(rows)
        res["curve"][str(n)] = agg; print("curve", n, agg, flush=True)
    win = [n for n in Ns if res["curve"][str(n)]["cross_mid"] < res["curve"][str(n)]["dose_mid"]
           and res["curve"][str(n)]["wins_mid"] >= 0.8 * res["curve"][str(n)]["reps"]]
    # N*: smallest N from which the cross map beats dose-only at every larger tested N
    nstar = None
    for n in Ns:
        if all(m in win for m in Ns if m >= n): nstar = n; break
    res["N_star"] = nstar
for t in ("ref1_harm", "eot", "ign1_fict"):
    A = res["arch"][t]; print(t, "n_eff", A["n_eff"], "frac", A["n_eff_frac"], "n50", A["n50"], "n80", A["n80"], A["share_kind"], A["share_depth"], A["top"][:5])
print("IG", res["ig"]); print("N*", res.get("N_star"))
json.dump(res, open(a.out, "w"), indent=1)
