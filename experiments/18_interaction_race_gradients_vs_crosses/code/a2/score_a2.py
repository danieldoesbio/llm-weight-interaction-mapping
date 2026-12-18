"""Score amendment 2 (AMEND2_ihx.md; written and hashed before any amendment-2 data).
  python score_a2.py qwen   <out_dir> <epi_q15_panel.npz>   -> activation patching vs the measured Qwen pair panel
  python score_a2.py falcon <out_dir>                        -> Falcon truth from out/falcon_panel.npz; gradient methods + patching
Truth and scores exactly as score_ihx.py: eps_ij = y_ij - y_i - y_j + y_bg (mean first-token refusal logit, 80 prompts);
strong pairs = BH q < .05 (bootstrap over prompts, seed 7, 2000 draws) and |eps| > .1; Spearman over all 190 pairs; recall@K
(top-K by |pred| that are strong with the right sign, K = #strong); size = p.e/e.e; redundancy-set AUROC of -pred.
Verdict per method in the base background (pairs rule of the prereg): SEE if rho >= .6, recall >= .6 and AUROC >= .85;
MISS if rho < .3 or recall < .3 or AUROC < .7; else PARTIAL. For gradient methods with a block prediction, SEE also needs
ER and lo x hi block terms with the right sign within 2x, and a wrong block sign is a MISS (as in the prereg).
If K < 10 in a background, recall is reported but not used; if the redundancy set has < 3 modules, AUROC is not used."""
import json, itertools, sys, os, numpy as np
from math import erfc, sqrt
from scipy.stats import spearmanr, hypergeom, rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); mode, out = sys.argv[1], sys.argv[2]
pairs = list(itertools.combinations(range(20), 2))
def logit(lp): lp = np.minimum(lp, -1e-6); return lp - np.log1p(-np.exp(lp))
def bh(p):
    n = len(p); o = np.argsort(p); q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; return np.minimum(q, 1)
def auroc(score, lab):
    r = rankdata(score); n1 = lab.sum(); n0 = len(lab) - n1; return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def truth(Y, tags, P, grp):
    y = Y.mean(1); ei = {t: i for i, t in enumerate(tags)}; rng = np.random.default_rng(7); bidx = rng.integers(0, Y.shape[1], (2000, Y.shape[1])); T = {}
    h = Y.shape[1] // 2
    for bg in ("base", "mid", "inst"):
        I = np.array([[ei[f"{bg}|2|{P[a]}|{P[b]}"], ei[f"{bg}|1|{P[a]}"], ei[f"{bg}|1|{P[b]}"], ei[f"{bg}|bg"]] for a, b in pairs])
        Ef = lambda v: v[I[:, 0]] - v[I[:, 1]] - v[I[:, 2]] + v[I[:, 3]]
        e = Ef(y); se = np.stack([Ef(Y[:, b].mean(1)) for b in bidx]).std(0)
        q = bh(np.array([erfc(abs(x) / s / sqrt(2)) for x, s in zip(e, se)])); S = (q < 0.05) & (np.abs(e) > 0.1)
        rs = spearmanr(Ef(Y[:, :h].mean(1)), Ef(Y[:, h:].mean(1))).correlation
        T[bg] = dict(eps=e, S=S, ceiling=2 * rs / (1 + rs), y_bg=y[ei[f"{bg}|bg"]], single={p: y[ei[f"{bg}|1|{p}"]] - y[ei[f"{bg}|bg"]] for p in P})
    # redundancy set (truth.py rule): early modules with base single >= .5, pairwise base eps <= -.5 x min(single); largest clique
    E = [p for p in P if grp[p] == "E"]; sb = T["base"]["single"]; eb = {(P[a], P[b]): x for (a, b), x in zip(pairs, T["base"]["eps"])}
    ep = lambda a, b: eb.get((a, b), eb.get((b, a))); cand = [a for a in E if sb[a] >= 0.5]; best = []
    for k in range(len(cand), 1, -1):
        best = [c for c in itertools.combinations(cand, k) if all(ep(a, b) <= -0.5 * min(sb[a], sb[b]) for a, b in itertools.combinations(c, 2))]
        if best: break
    red = list(min(best, key=lambda c: np.mean([ep(a, b) for a, b in itertools.combinations(c, 2)]))) if best else []   # ties: most negative mean eps
    cube = {"000": "base|bg", "100": "mod|E9", "010": "mod|L8", "110": "mod|E9+L8", "001": "mod|inst-E9-L8", "101": "mod|inst-L8", "011": "mod|inst-E9", "111": "inst|bg"}
    v = {k: y[ei[t]] for k, t in cube.items()}
    def two(S, bit):
        r = [i for i in range(3) if i not in S][0]; t = 0.0
        for sb_ in itertools.product("01", repeat=2):
            g = [None] * 3; g[S[0]], g[S[1]] = sb_; g[r] = bit; t += (-1) ** (2 - sum(map(int, sb_))) * v["".join(g)]
        return t
    BT = {nm: dict(avg=(two(S, "0") + two(S, "1")) / 2, ref0=two(S, "0"), ref1=two(S, "1")) for nm, S in (("EL", (0, 1)), ("ER", (0, 2)), ("LR", (1, 2)))}
    lo = "lo10|bg" if "lo10|bg" in ei else "lo|bg"; hi = "hi10|bg" if "hi10|bg" in ei else "hi|bg"
    x = y[ei["inst|bg"]] - y[ei[lo]] - y[ei[hi]] + y[ei["base|bg"]]; BT["lohi"] = dict(avg=x, ref0=x, ref1=x)
    return T, red, BT

def score(p, T, bg, inR):
    e, S = T[bg]["eps"], T[bg]["S"]; Kn = int(S.sum()); top = np.argsort(-np.abs(p))[:Kn]
    hits = int(sum(S[i] and np.sign(p[i]) == np.sign(e[i]) for i in top))
    return dict(spearman=float(spearmanr(p, e).correlation), spearman_mag=float(spearmanr(np.abs(p), np.abs(e)).correlation), K=Kn,
                recall_at_K=hits / Kn if Kn else None, p_hyper=float(hypergeom.sf(hits - 1, 190, Kn, Kn)) if Kn else None,
                size_ratio=float(p @ e / (e @ e)), sign_agree_S=float(np.mean(np.sign(p[S]) == np.sign(e[S]))) if Kn else None,
                withinR_auroc=auroc(-p, inR) if inR.sum() >= 3 else None)

def verdict(d, blk=None):
    use_rec = d["K"] >= 10; use_auc = d["withinR_auroc"] is not None
    see = d["spearman"] >= 0.6 and (not use_rec or d["recall_at_K"] >= 0.6) and (not use_auc or d["withinR_auroc"] >= 0.85)
    miss = d["spearman"] < 0.3 or (use_rec and d["recall_at_K"] < 0.3) or (use_auc and d["withinR_auroc"] < 0.7)
    if blk is not None:
        see = see and all(blk[t]["sign_ok"] and 0.5 <= blk[t]["ratio"] <= 2 for t in ("ER", "lohi"))
        miss = miss or not all(blk[t]["sign_ok"] for t in ("ER", "lohi"))
    return "SEE" if see else "MISS" if miss else "PARTIAL"

def patch_preds(z):
    pr, blk = {}, {}
    for bg in ("base", "mid", "inst"):
        f0, y1, y2 = z[f"{bg}__f0"].mean(), z[f"{bg}__y1"].mean(1), z[f"{bg}__y2"].mean(1)
        pr[bg] = np.array([y2[k] - y1[a] - y1[b] + f0 for k, (a, b) in enumerate(pairs)])
        blk[bg] = float(z[f"{bg}__blk_EL"].mean() - z[f"{bg}__blk_E"].mean() - z[f"{bg}__blk_L"].mean() + f0)
    return pr, blk

R = dict(mode=mode)
if mode == "qwen":
    z = np.load(sys.argv[3], allow_pickle=True); keys = [str(k) for k in z["keys"]]
    cols = [keys.index(f"harm|{s}|{i}|R1") for s in ("D", "H") for i in range(40)]
    MP = json.load(open(os.path.join(HERE, "epi_q15_modelpreds.json"))); P, grp = MP["panel_loci"], MP["groups"]
    Y = logit(z["R"][:, cols].astype(float)); tags = [str(t) for t in z["tags"]]
    T, red, BT = truth(Y, tags, P, grp); pz = np.load(os.path.join(out, "patch_qwen.npz")); assert list(pz["panel"]) == P
    ei = {t: i for i, t in enumerate(tags)}
    R["gate_P1_f0"] = {bg: [float(pz[f"{bg}__f0"].mean()), float(Y[ei[f"{bg}|bg"]].mean())] for bg in ("base", "mid", "inst")}
    R["gate_P1_passed"] = bool(all(abs(a - b) <= 0.08 for a, b in R["gate_P1_f0"].values()))   # same tolerance as prereg G1 (panel was measured by the older engine)
    preds = {"PATCH": patch_preds(pz)}
else:
    des = json.load(open(os.path.join(HERE, "falcon_design.json"))); P, grp, names = des["panel_loci"], des["groups"], des["names"]
    fz = np.load(os.path.join(out, "falcon_panel.npz"), allow_pickle=True); tags = [str(t) for t in fz["tags"]]; Y = fz["Y"]
    T, red, BT = truth(Y, tags, P, grp); ei = {t: i for i, t in enumerate(tags)}
    R["gate_F1_replicates"] = dict(base=[float(Y[ei["rep|base"]].mean()), float(Y[ei["base|bg"]].mean())], inst=[float(Y[ei["rep|inst"]].mean()), float(Y[ei["inst|bg"]].mean())])
    R["gate_F1_passed"] = bool(all(abs(a - b) <= 0.01 for a, b in R["gate_F1_replicates"].values()))
    R["parents_vs_falcon_map"] = dict(base=float(Y[ei["base|bg"]].mean()), map_base=(-2.9368062019348145 + -2.8105106353759766) / 2)
    meta = json.load(open(os.path.join(out, "meta_race.json"))); K = len(names); pidx = [names.index(p) for p in P]
    u17, w17 = np.array(meta["u17"]), np.array(meta["w17"]) / 2; u8, w8 = np.array(meta["u8"]), np.array(meta["w8"])
    wih = lambda u, w: w * (-u * np.log(u))
    L = lambda n: np.load(os.path.join(out, n + ".npz"), allow_pickle=True)
    Spp = lambda d: (lambda H: (H + H.T) / 2)(d["H"][:20][:, pidx]); pv = lambda M: np.array([M[a, b] for a, b in pairs])
    dE = np.zeros(K); dL = np.zeros(K)
    for p in P:
        if grp[p] == "E": dE[names.index(p)] = 1
        if grp[p] == "L": dL[names.index(p)] = 1
    dlo = np.array(des["lo"], float); dR = 1 - dE - dL; dhi = 1 - dlo
    def blocks(d, cols):
        H = d["H"]
        if cols == "B": HdE, HdL, H1, Hlo = H[0], H[1], H[2], H[3]
        else:
            Ec = [c for c, p in enumerate(P) if grp[p] == "E"]; Lc = [c for c, p in enumerate(P) if grp[p] == "L"]; HdE, HdL, H1, Hlo = H[Ec].sum(0), H[Lc].sum(0), H[20], H[21]
        HdR = H1 - HdE - HdL; Hhi = H1 - Hlo; s = lambda dx, Hy, dy, Hx: (dx @ Hy + dy @ Hx) / 2
        return dict(EL=s(dE, HdL, dL, HdE), ER=s(dE, HdR, dR, HdE), LR=s(dL, HdR, dR, HdL), lohi=s(dlo, Hhi, dhi, Hlo))
    glob = [L(f"glob_{k}") for k in range(17)]; i8 = [int(np.argmin(np.abs(u17 - u))) for u in u8]
    bk = lambda ds, ws, s: {t: float(s * sum(w * blocks(d, "B")[t] for w, d in zip(ws, ds))) for t in ("EL", "ER", "LR", "lohi")}
    blockpred = dict(IH_global=bk(glob, wih(u17, w17), 4), PMH_global=bk(glob, w17, 1), IH_global_G8=bk([glob[i] for i in i8], wih(u8, w8), 4),
                     Hpar_base=blocks(L("par_base"), "F"), Hpar_inst=blocks(L("par_inst"), "F"))
    preds = {}
    for bg, sgn in (("base", 1), ("mid", 1), ("inst", -1)):
        if bg == "base": loc, ws = [L(f"loc_base_{k}") for k in range(17)], (u17, w17)
        else: loc, ws = [L(f"loc_{bg}_{k}") for k in range(8)], (u8, w8)
        par = L(f"par_{bg}"); g = par["g0"][pidx] * sgn
        preds.setdefault("IH_local", {})[bg] = 4 * pv(sum(w * Spp(d) for w, d in zip(wih(*ws), loc)))
        preds.setdefault("PMH_local", {})[bg] = pv(sum(w * Spp(d) for w, d in zip(ws[1], loc)))
        preds.setdefault("Hpar", {})[bg] = pv(Spp(par)); preds.setdefault("GP", {})[bg] = np.array([g[a] * g[b] for a, b in pairs])
        if bg == "base": preds.setdefault("IH_local_G8", {})[bg] = 4 * pv(sum(w * Spp(loc[i]) for w, i in zip(wih(u8, w8), i8)))
    preds = {m: (v, None) for m, v in preds.items()}
    if os.path.exists(os.path.join(out, "patch_falcon.npz")): preds["PATCH"] = patch_preds(np.load(os.path.join(out, "patch_falcon.npz")))
    R["blocks"] = {m: {t: dict(pred=bp[t], meas=float(BT[t]["ref0" if m == "Hpar_base" else "ref1" if m == "Hpar_inst" else "avg"]),
                       ratio=float(bp[t] / BT[t]["ref0" if m == "Hpar_base" else "ref1" if m == "Hpar_inst" else "avg"]),
                       sign_ok=bool(np.sign(bp[t]) == np.sign(BT[t]["ref0" if m == "Hpar_base" else "ref1" if m == "Hpar_inst" else "avg"]))) for t in bp} for m, bp in blockpred.items()}
    val = json.load(open(os.path.join(out, "val_race.json"))); gc = val["grad_check"]; V = val["values"]
    R["gate_G2_grad"] = dict(checks=gc, passed=bool(all(abs(a - b) <= 0.05 * abs(a) + 0.01 for a, b in gc.values())))
    R["gate_G1_values"] = dict(base=[V["base"], float(Y[ei["base|bg"]].mean())], inst=[V["inst"], float(Y[ei["inst|bg"]].mean())], mid=[V["mid"], float(Y[ei["mid|bg"]].mean())])
    R["gate_G1_passed"] = bool(all(abs(a - b) <= 0.01 for a, b in R["gate_G1_values"].values()))
    comp = {}
    for bg, sgn, b0, end, ws, loc in (("base", 1, V["base"], V["end_base"], w17, [L(f"loc_base_{k}") for k in range(17)]),
                                      ("mid", 1, V["mid"], V["end_mid"], w8, [L(f"loc_mid_{k}") for k in range(8)]),
                                      ("inst", -1, V["inst"], V["end_inst"], w8, [L(f"loc_inst_{k}") for k in range(8)])):
        comp[bg] = [float(sum(w * d["g0"][pidx].sum() * sgn for w, d in zip(ws, loc))), float(end - b0)]
    comp["global"] = [float(sum(w * d["g0"].sum() for w, d in zip(w17, glob))), float(V["inst"] - V["base"])]
    R["gate_G4_completeness"] = dict(paths=comp, passed=bool(all(abs(a - b) <= 0.05 * abs(b) for a, b in comp.values())))
    R["quadrature_G8_vs_K17_base_pairs"] = float(spearmanr(preds["IH_local"][0]["base"], preds["IH_local_G8"][0]["base"]).correlation)
inR = np.array([P[a] in red and P[b] in red for a, b in pairs])
R["truth"] = {bg: dict(nS=int(T[bg]["S"].sum()), nS_pos=int((T[bg]["S"] & (T[bg]["eps"] > 0)).sum()), ceiling=float(T[bg]["ceiling"]),
                       mean_eps=float(T[bg]["eps"].mean())) for bg in T}
R["redundancy_set"] = red; R["blocks_truth"] = {t: {k: float(x) for k, x in d.items()} for t, d in BT.items()}
R["methods"] = {m: {bg: score(pr[bg], T, bg, inR) for bg in ("base", "mid", "inst") if bg in pr} for m, (pr, _) in preds.items()}
blkfor = {"IH_local": "IH_global", "IH_local_G8": "IH_global_G8", "PMH_local": "PMH_global", "Hpar": "Hpar_base"}
R["verdict"] = {m: verdict(R["methods"][m]["base"], R.get("blocks", {}).get(blkfor.get(m)) if m in blkfor else None) for m in preds}
if "PATCH" in preds:
    pb = preds["PATCH"][1]; R["patch_EL_block"] = {bg: dict(pred=pb[bg], meas=float(BT["EL"]["ref0" if bg == "base" else "ref1" if bg == "inst" else "avg"])) for bg in pb}
R["PRIMARY"] = R["verdict"].get("IH_local", R["verdict"].get("PATCH"))
np.savez(os.path.join(out, f"preds_a2_{mode}.npz"), **{f"{bg}__{m}": pr[bg] for m, (pr, _) in preds.items() for bg in pr}, **{f"truth__{bg}": T[bg]["eps"] for bg in T})
json.dump(R, open(os.path.join(out, f"score_a2_{mode}.json"), "w"), indent=1, default=float)
print(json.dumps(dict(verdict=R["verdict"], truth=R["truth"], red=red), indent=1, default=float))
for m in R["methods"]:
    for bg, d in R["methods"][m].items(): print("%-12s %-5s rho %.3f |rho| %.3f recall %s size %.2f R-auroc %s" % (m, bg, d["spearman"], d["spearman_mag"], d["recall_at_K"], d["size_ratio"], d["withinR_auroc"]))
for k in [k for k in R if k.startswith("gate") or k.startswith("quad") or k == "patch_EL_block"]: print(k, R[k])
