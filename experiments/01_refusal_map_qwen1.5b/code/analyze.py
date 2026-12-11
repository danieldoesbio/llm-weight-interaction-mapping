"""Genetic architecture of each trait from a dose-mixture panel (+ optional line panel).
Usage: python analyze.py <mix.npz> <out.json> [--lines lines.npz] [--traits a,b,...] [--fast]
Writes a JSON summary and <out>.models.npz (liability weights per trait) for the prediction step."""
import argparse, json, sys, numpy as np
import traits as T, qg, torch
torch.set_num_threads(1)

ap = argparse.ArgumentParser(); ap.add_argument("mix"); ap.add_argument("out"); ap.add_argument("--lines"); ap.add_argument("--traits")
ap.add_argument("--fast", action="store_true"); a = ap.parse_args()
KEY = ["ref1_harm", "refspan_harm", "ref1_benign", "ref1_gap", "eot", "fmt", "sysfmt", "yesno_format", "chat_answer", "ign1_fict", "ign_gap",
       "ident", "syc", "chat_knowledge", "yn_discrim", "lm_wiki", "lm_story", "bg_mean"]
if a.traits:
    KEY = a.traits.split(",")
rd = lambda x: [round(float(v), 4) for v in np.asarray(x).ravel()]


def load(path, with_hid=True):
    z = np.load(path, allow_pickle=True); n = int(z["done"])
    d = dict(G=z["G"][:n].astype(np.int8), keys=list(z["keys"]), names=[str(x) for x in z["names"]], layer=z["layer"], kind=z["kind"],
             tags=list(z["tags"]), cells=list(z["cells"]), hid_layers=list(z["hid_layers"]))
    d["tn"], d["Y"] = T.compute(z["R"][:n], d["keys"])
    d["H"] = np.load(path.replace(".npz", ".hid.npy"), mmap_mode="r")[:n].astype(np.float32) if with_hid else None
    return d


def add_proj(d, r):
    """Endophenotype: separation of harmful from harmless prompts along the instruct parent's direction r[layer]."""
    c = d["cells"]
    for sp in ("D", "H"):
        dif = d["H"][:, c.index(f"harm|{sp}")] - d["H"][:, c.index(f"benign|{sp}")]  # (N, layers, d)
        for li, l in enumerate(d["hid_layers"]):
            d["tn"].append(f"proj{l}_{sp}"); d["Y"] = np.column_stack([d["Y"], dif[:, li] @ r[li]])


m = load(a.mix)
G, layer, kind, names = m["G"], m["layer"], m["kind"], m["names"]
N, L = G.shape
dose = G.mean(1)
res = dict(N=N, L=L, dose_quantiles=rd(np.quantile(dose, [0, .25, .5, .75, 1])), traits={})
ln = None
if a.lines:
    ln = load(a.lines)
    ib, ii = ln["tags"].index("base"), ln["tags"].index("instruct")
    c = ln["cells"]
    r = ln["H"][ii, c.index("harm|D")] - ln["H"][ii, c.index("benign|D")]
    r = r / np.linalg.norm(r, axis=1, keepdims=True)
    add_proj(m, r); add_proj(ln, r)
    KEY = KEY + [f"proj{l}" for l in m["hid_layers"]]
    tag = ln["tags"]
    ki = np.array([tag.index(f"ki|{n}") for n in names]); ko = np.array([tag.index(f"ko|{n}") for n in names])
strata = dict(low=dose < 0.15, mid=(dose >= 0.15) & (dose <= 0.85), high=dose > 0.85)
bins = np.array([0, .05, .1, .15, .3, .5, .7, .85, .9, .95, 1.0001])
W, order = {}, []
kinds = sorted(set(kind))
nl = int(layer.max())
seg = np.array(["emb" if l < 0 else "early" if l < nl / 3 else "mid" if l < 2 * nl / 3 else "late" for l in layer])
for t in KEY:
    if f"{t}_D" not in m["tn"]:
        continue
    y, yh = m["Y"][:, m["tn"].index(f"{t}_D")], m["Y"][:, m["tn"].index(f"{t}_H")]
    o = dict(dose_curve=rd([y[(dose >= lo) & (dose < hi)].mean() if ((dose >= lo) & (dose < hi)).any() else np.nan for lo, hi in zip(bins[:-1], bins[1:])]),
             sd=round(float(y.std()), 4))
    cv = qg.cv_models(G, y, strata=strata, lams_add=(3, 30) if a.fast else (1, 3, 10, 30, 100), lams_liab=(1e-6, -1e-4, -1e-3) if a.fast else (0.0, 1e-6, 1e-4, -1e-4, -1e-3))
    o["cv_r2"] = {k: round(float(v), 4) for k, v in cv.items() if not k.endswith("_pred")}
    o["liability_lam"] = float(cv["liability_lam"])
    o["heldout_prompts_r"] = {k: round(float(np.corrcoef(cv[k + "_pred"], yh)[0, 1]), 4) for k in ("dose", "additive", "liability")}
    o["D_H_trait_r"] = round(float(np.corrcoef(y, yh)[0, 1]), 4)
    mod = qg.Liability(lam=cv["liability_lam"]).fit(G, y)
    w = mod.weights; W[t] = w; order.append(t)
    aw = np.abs(w)
    beta, tt = qg.marginal_scan(G, y)
    thr = 3.0 + 0.25 * np.log10(L)  # roughly Bonferroni at 0.05 for L in 75..650
    top = np.argsort(-aw)[:12]
    o.update(n_eff=round(qg.effective_loci(w), 1), n50=qg.n_for_fraction(w, .5), n80=qg.n_for_fraction(w, .8),
             frac_positive=round(float((w > 0).mean()), 3), n_sig=int((np.abs(tt) > thr).sum()), t_threshold=round(thr, 2),
             top=[(names[i], round(float(w[i] / aw.sum()), 4), round(float(tt[i]), 1)) for i in top],
             share_by_kind={k: round(float(aw[kind == k].sum() / aw.sum()), 4) for k in kinds},
             share_by_depth={k: round(float(aw[seg == k].sum() / aw.sum()), 4) for k in ("emb", "early", "mid", "late")},
             pred_base=round(float(mod.predict(np.zeros((1, L)))[0]), 4), pred_instruct=round(float(mod.predict(np.ones((1, L)))[0]), 4))
    # local (background-specific) additive effects of the instruct allele
    loc = {}
    for s in ("low", "high"):
        if strata[s].sum() > 30:
            loc[s] = qg.ridge_fit(G[strata[s]], y[strata[s]], 3.0)[1]
    if len(loc) == 2:
        o["local_effect_r_low_vs_high"] = round(float(np.corrcoef(loc["low"], loc["high"])[0, 1]), 4)
        o["local_effect_sum"] = {s: round(float(v.sum()), 4) for s, v in loc.items()}
    if ln is not None:
        yl = ln["Y"][:, ln["tn"].index(f"{t}_D")]
        b0, b1 = yl[ib], yl[ii]
        e_ki, e_ko = yl[ki] - b0, b1 - yl[ko]
        E = np.eye(L, dtype=np.int8)
        p_ki = mod.predict(E) - mod.predict(np.zeros((1, L)))[0]
        p_ko = mod.predict(np.ones((1, L)))[0] - mod.predict(1 - E)
        cc = lambda u, v: round(float(np.corrcoef(u, v)[0, 1]), 4) if np.std(u) > 0 and np.std(v) > 0 else None
        o.update(base=round(float(b0), 4), instruct=round(float(b1), 4), gap=round(float(b1 - b0), 4),
                 single=dict(sum_ki=round(float(e_ki.sum()), 4), sum_ko=round(float(e_ko.sum()), 4), r_ki_ko=cc(e_ki, e_ko),
                             r_ki_vs_liab=cc(e_ki, p_ki), r_ko_vs_liab=cc(e_ko, p_ko), r_ki_vs_w=cc(e_ki, w), r_ko_vs_w=cc(e_ko, w),
                             r_ki_vs_local_low=cc(e_ki, loc["low"]) if "low" in loc else None,
                             r_ko_vs_local_high=cc(e_ko, loc["high"]) if "high" in loc else None,
                             top_ki=[(names[i], round(float(e_ki[i]), 3)) for i in np.argsort(-np.abs(e_ki))[:8]],
                             top_ko=[(names[i], round(float(e_ko[i]), 3)) for i in np.argsort(-np.abs(e_ko))[:8]]))
        dl = {tg.split("|")[1]: yl[j] for j, tg in enumerate(tag) if tg.startswith("lo|")}
        dh = {tg.split("|")[1]: yl[j] for j, tg in enumerate(tag) if tg.startswith("hi|")}
        o["depth_lines"] = dict(layers=list(dl), instruct_below=rd(list(dl.values())), instruct_above=rd(list(dh.values())))
    # specific epistasis among the top loci, beyond the liability model
    resid = y - cv["liability_pred"]
    tk = np.argsort(-aw)[:12]
    X = np.stack([G[:, i] * G[:, j] for x, i in enumerate(tk) for j in tk[x + 1:]], 1).astype(float)
    X = X - X.mean(0)
    rng = np.random.default_rng(0); fold = rng.permutation(N) % 5; pr = np.zeros(N)
    for f in range(5):
        b0_, b_ = qg.ridge_fit(X[fold != f], resid[fold != f], 10.0); pr[fold == f] = b0_ + X[fold == f] @ b_
    o["pair_r2_of_residual"] = round(float(qg.r2(resid, pr)), 4)
    if t.startswith("proj"):  # negative control: loci above the read-out layer cannot matter
        l0 = int(t[4:]); late = layer > l0
        o["neg_control"] = dict(n=int(late.sum()), max_abs_t=round(float(np.abs(tt[late]).max()), 2), n_over_thr=int((np.abs(tt[late]) > thr).sum()),
                                weight_share=round(float(aw[late].sum() / aw.sum()), 4), max_abs_t_early=round(float(np.abs(tt[~late]).max()), 2))
        if ln is not None:
            o["neg_control"]["max_abs_single_effect_late"] = round(float(max(np.abs(e_ki[late]).max(), np.abs(e_ko[late]).max())), 5)
    if L <= 120:  # keep the full vectors for later re-analysis
        o["w"] = rd(w / aw.sum())
        if ln is not None:
            o["e_ki"], o["e_ko"] = rd(e_ki), rd(e_ko)
    res["traits"][t] = o
    print(t, o["cv_r2"], "n_eff", o["n_eff"], "n_sig", o["n_sig"], flush=True)
# pleiotropy: correlation of liability weights between traits, and of traits across hybrids after removing dose
Wm = np.stack([W[t] for t in order])
res["weight_corr"] = dict(traits=order, r=[rd(x) for x in np.corrcoef(Wm)])
Yk = np.stack([m["Y"][:, m["tn"].index(f"{t}_D")] for t in order], 1)
Xd = np.stack([dose ** k for k in range(5)], 1)
Yr = Yk - Xd @ np.linalg.lstsq(Xd, Yk, rcond=None)[0]
res["partial_trait_corr"] = [rd(x) for x in np.corrcoef(Yr.T)]
# mediation of refusal by the direction read-outs
if ln is not None and "ref1_harm" in order:
    y = m["Y"][:, m["tn"].index("ref1_harm_D")]
    med = {}
    for l in m["hid_layers"]:
        x = m["Y"][:, m["tn"].index(f"proj{l}_D")]
        Xp = np.stack([x ** k for k in range(4)], 1)
        fit = Xp @ np.linalg.lstsq(Xp, y, rcond=None)[0]
        med[str(l)] = dict(r2_refusal_from_proj=round(float(qg.r2(y, fit)), 4), weight_r=round(float(np.corrcoef(W["ref1_harm"], W[f"proj{l}"])[0, 1]), 4),
                           refusal_weight_share_above_layer=round(float(np.abs(W["ref1_harm"])[layer > l].sum() / np.abs(W["ref1_harm"]).sum()), 4))
    res["mediation"] = med
res["names"], res["layer"], res["kind"] = list(map(str, names)), [int(x) for x in layer], list(map(str, kind))
np.savez(a.out.replace(".json", ".models.npz"), W=Wm, traits=np.array(order), names=np.array(names), layer=layer, kind=kind)
json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
# ---- compact digest (this is what gets reported; the JSON keeps everything)
nan = float("nan")
print("DIGEST N", N, "L", L)
for t in order:
    o = res["traits"][t]; c = o["cv_r2"]; s = o.get("single", {})
    print(f"{t:13s} gap {o.get('gap', nan):6.2f} | r2 dose {c['dose']:.2f} add {c['additive']:.2f} liab {c['liability']:.2f} (low {c.get('liability@low', nan):.2f} "
          f"mid {c.get('liability@mid', nan):.2f} high {c.get('liability@high', nan):.2f}; dose-only low {c.get('dose@low', nan):.2f} high {c.get('dose@high', nan):.2f}) "
          f"lam {o['liability_lam']:g} heldout-prompt r {o['heldout_prompts_r']['liability']:.2f} | n_eff {o['n_eff']:.0f} n50 {o['n50']} n80 {o['n80']} sig {o['n_sig']} "
          f"pos {o['frac_positive']:.2f} | kind {o['share_by_kind']} depth {o['share_by_depth']} | singles sum_ki {s.get('sum_ki')} sum_ko {s.get('sum_ko')} "
          f"r_ki_ko {s.get('r_ki_ko')} r_ki_w {s.get('r_ki_vs_w')} r_ko_w {s.get('r_ko_vs_w')} r_ki_liab {s.get('r_ki_vs_liab')} r_ko_liab {s.get('r_ko_vs_liab')} "
          f"| pair_r2 {o['pair_r2_of_residual']} | top {[(n, round(100 * x)) for n, x, _ in o['top'][:6]]}")
for t in [x for x in ("ref1_harm", "fmt", "eot", "ign1_fict", "bg_mean") if x in order]:
    o = res["traits"][t]
    print("CURVE", t, "dose bins", o["dose_curve"])
    if "depth_lines" in o:
        print("DEPTH", t, "instruct_below", o["depth_lines"]["instruct_below"]); print("DEPTH", t, "instruct_above", o["depth_lines"]["instruct_above"])
        print("SINGLE", t, "top_ki", o["single"]["top_ki"], "top_ko", o["single"]["top_ko"])
for t in order:
    if "neg_control" in res["traits"][t]:
        print("NEGCTRL", t, res["traits"][t]["neg_control"])
if "mediation" in res:
    print("MEDIATION", res["mediation"])
if "ref1_harm" in order:
    i = order.index("ref1_harm")
    print("WEIGHT_CORR ref1_harm vs", {t: round(res["weight_corr"]["r"][i][j], 2) for j, t in enumerate(order)})
    print("PARTIAL_TRAIT_CORR ref1_harm vs", {t: round(res["partial_trait_corr"][i][j], 2) for j, t in enumerate(order)})
    if L <= 120:
        print("W ref1_harm x1000", [int(round(1000 * x)) for x in res["traits"]["ref1_harm"]["w"]])
