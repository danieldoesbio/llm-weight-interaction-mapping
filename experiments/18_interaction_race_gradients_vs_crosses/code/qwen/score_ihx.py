"""Score the interaction race (written and hashed before any gradient data existed; see PREREG_ihx.md).
Usage: python score_ihx.py <out_dir> <panel.npz> [--json result.json]
Truth: measured pair interactions eps_ij in the epistasis panel (base, mid, Instruct backgrounds) and 2^3 / 2x2 block terms.
Predictions: Integrated Hessians (Janizek et al. 2020, x4 scaling) on background-local paths (primary) and on the global
base->Instruct path, path-mean Hessian, Hessian at the background point, gradient product; reference (not a gradient
method): measured singles + shared liability curve."""
import json, itertools, sys, os, numpy as np
from scipy.stats import spearmanr, hypergeom
from scipy.optimize import brentq
out, panel = sys.argv[1], sys.argv[2]
res_path = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else os.path.join(out, "score.json")
HERE = os.path.dirname(os.path.abspath(__file__))
meta = json.load(open(os.path.join(out, "meta.json"))); val = json.load(open(os.path.join(out, "val.json")))
MP = json.load(open(os.path.join(HERE, "epi_q15_modelpreds.json"))); P = MP["panel_loci"]; grp = MP["groups"]; names = MP["names"]
K = len(names); pidx = [names.index(p) for p in P]; pairs = list(itertools.combinations(range(20), 2))
u8, w8, u4, w4 = map(np.array, (meta["u8"], meta["w8"], meta["u4"], meta["w4"]))
wih8, wih4 = w8 * (-u8 * np.log(u8)), w4 * (-u4 * np.log(u4))
# ---------------- truth
def logit(lp): lp = np.minimum(lp, -1e-6); return lp - np.log1p(-np.exp(lp))
z = np.load(panel, allow_pickle=True); keys = [str(k) for k in z["keys"]]
cols = [keys.index(f"harm|{s}|{i}|R1") for s in ("D", "H") for i in range(40)]
Y = logit(z["R"][:, cols].astype(float)); y = Y.mean(1); tags = [str(t) for t in z["tags"]]; ei = {t: i for i, t in enumerate(tags)}
rng = np.random.default_rng(7); bidx = rng.integers(0, 80, (2000, 80))
from math import erfc, sqrt
def bh(p):
    n = len(p); o = np.argsort(p); q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; return np.minimum(q, 1)
T = {}
for bg in ("base", "mid", "inst"):
    I = np.array([[ei[f"{bg}|2|{P[a]}|{P[b]}"], ei[f"{bg}|1|{P[a]}"], ei[f"{bg}|1|{P[b]}"], ei[f"{bg}|bg"]] for a, b in pairs])
    Ef = lambda v: v[I[:, 0]] - v[I[:, 1]] - v[I[:, 2]] + v[I[:, 3]]
    e = Ef(y); se = np.stack([Ef(Y[:, b].mean(1)) for b in bidx]).std(0)
    q = bh(np.array([erfc(abs(x) / s / sqrt(2)) for x, s in zip(e, se)])); S = (q < 0.05) & (np.abs(e) > 0.1)
    rs = spearmanr(Ef(Y[:, :40].mean(1)), Ef(Y[:, 40:].mean(1))).correlation
    T[bg] = dict(eps=e, S=S, ceiling=2 * rs / (1 + rs), y_bg=y[ei[f"{bg}|bg"]], y1=np.array([y[ei[f"{bg}|1|{p}"]] for p in P]),
                 y2=np.array([y[ei[f"{bg}|2|{P[a]}|{P[b]}"]] for a, b in pairs]))
RED = ["L0.mlp", "L1.mlp", "L2.mlp", "L3.mlp", "L4.mlp", "L0.attn"]          # redundancy set (truth.py rule, stated in prereg)
inR = np.array([P[a] in RED and P[b] in RED for a, b in pairs])
cube = {"000": "base|bg", "100": "mod|E9", "010": "mod|L8", "110": "mod|E9+L8", "001": "mod|inst-E9-L8", "101": "mod|inst-L8", "011": "mod|inst-E9", "111": "inst|bg"}
v = {k: y[ei[t]] for k, t in cube.items()}
def two(S, bgbit):   # 2x2 term over blocks S (indices into E,L,R) with the remaining block at bgbit
    r = [i for i in range(3) if i not in S][0]; t = 0.0
    for sb in itertools.product("01", repeat=2):
        g = [None] * 3; g[S[0]], g[S[1]] = sb; g[r] = bgbit; t += (-1) ** (2 - sum(map(int, sb))) * v["".join(g)]
    return t
BT = {nm: dict(avg=(two(S, "0") + two(S, "1")) / 2, ref0=two(S, "0"), ref1=two(S, "1")) for nm, S in (("EL", (0, 1)), ("ER", (0, 2)), ("LR", (1, 2)))}
BT["lohi"] = dict(avg=y[ei["inst|bg"]] - y[ei["lo10|bg"]] - y[ei["hi10|bg"]] + y[ei["base|bg"]]); BT["lohi"]["ref0"] = BT["lohi"]["ref1"] = BT["lohi"]["avg"]
# ---------------- predictions
L = lambda name: np.load(os.path.join(out, name + ".npz"), allow_pickle=True)
def Spp(d):  # symmetrized 20x20 panel Hessian from a step file
    H = d["H"][:20][:, pidx]; return (H + H.T) / 2
def pv(M): return np.array([M[a, b] for a, b in pairs])
dE = np.zeros(K); dL = np.zeros(K)
for p in P:
    if grp[p] == "E": dE[names.index(p)] = 1
    if grp[p] == "L": dL[names.index(p)] = 1
lay = np.array(meta["layer"]); dlo = (lay <= 10).astype(float)
def blocks(d):
    H = d["H"]; Ecols = [c for c, p in enumerate(P) if grp[p] == "E"]; Lcols = [c for c, p in enumerate(P) if grp[p] == "L"]
    HdE, HdL, H1, Hlo = H[Ecols].sum(0), H[Lcols].sum(0), H[20], H[21]
    HdR = H1 - HdE - HdL; Hhi = H1 - Hlo; dR = 1 - dE - dL; dhi = 1 - dlo
    s = lambda dx, Hy, dy, Hx: (dx @ Hy + dy @ Hx) / 2
    return dict(EL=s(dE, HdL, dL, HdE), ER=s(dE, HdR, dR, HdE), LR=s(dL, HdR, dR, HdL), lohi=s(dlo, Hhi, dhi, Hlo))
pred, blockpred = {}, {}
glob8 = [L(f"glob_{k}") for k in range(8)]; glob4 = [L(f"glob4_{k}") for k in range(4)]
IHg = 4 * pv(sum(w * Spp(d) for w, d in zip(wih8, glob8))); PMHg = pv(sum(w * Spp(d) for w, d in zip(w8, glob8)))
IHg4 = 4 * pv(sum(w * Spp(d) for w, d in zip(wih4, glob4)))
bk = lambda ds, ws, s: {t: s * sum(w * blocks(d)[t] for w, d in zip(ws, ds)) for t in ("EL", "ER", "LR", "lohi")}
blockpred["IH_global"] = bk(glob8, wih8, 4); blockpred["PMH_global"] = bk(glob8, w8, 1); blockpred["IH_global_GL4"] = bk(glob4, wih4, 4)
blockpred["Hpar_base"] = blocks(L("par_base")); blockpred["Hpar_inst"] = blocks(L("par_inst"))
# reference: singles + shared curve (liability link fitted on the 400-hybrid panel; parameters copied from poel_a.json)
p0 = json.load(open(os.path.join(HERE, "poel_link.json")))["link"]
spf = lambda x: np.log1p(np.exp(-abs(x))) + max(x, 0)
phi = lambda zz: p0[0] + spf(p0[1]) / (1 + np.exp(-(zz + p0[2]))) + spf(p0[3]) * zz
def inv(yv):
    f = lambda zz: phi(zz) - yv
    return brentq(f, -60, 60) if f(-60) < 0 < f(60) else (-60.0 if f(-60) > 0 else 60.0)
for bg, sgn in (("base", 1), ("mid", 1), ("inst", -1)):
    loc = [L(f"loc_{bg}_{k}") for k in range(8)]; par = L(f"par_{bg}")
    g = par["g0"][pidx] * sgn
    zb = inv(T[bg]["y_bg"]); dz = np.array([inv(x) for x in T[bg]["y1"]]) - zb
    ref = np.array([phi(zb + dz[a] + dz[b]) - T[bg]["y1"][a] - T[bg]["y1"][b] + T[bg]["y_bg"] for a, b in pairs])
    pred[bg] = dict(IH_local=4 * pv(sum(w * Spp(d) for w, d in zip(wih8, loc))), PMH_local=pv(sum(w * Spp(d) for w, d in zip(w8, loc))),
                    IH_global=IHg, PMH_global=PMHg, Hpar=pv(Spp(par)), GP=np.array([g[a] * g[b] for a, b in pairs]), REF_singles_curve=ref)
# ---------------- scores
def auroc(score, lab):
    from scipy.stats import rankdata
    r = rankdata(score); n1 = lab.sum(); n0 = len(lab) - n1
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
R = dict(truth={bg: dict(nS=int(T[bg]["S"].sum()), ceiling=float(T[bg]["ceiling"]), mean_eps=float(T[bg]["eps"].mean())) for bg in T},
         blocks_truth=BT, methods={}, blocks={}, gates={})
for bg in T:
    e, S = T[bg]["eps"], T[bg]["S"]; Kn = int(S.sum()); R["methods"][bg] = {}
    for m, p in pred[bg].items():
        rho = spearmanr(p, e).correlation; rho_mag = spearmanr(np.abs(p), np.abs(e)).correlation
        top = np.argsort(-np.abs(p))[:Kn] if Kn else np.array([], int)
        hits = int(sum(S[i] and np.sign(p[i]) == np.sign(e[i]) for i in top))
        d = dict(spearman=float(rho), spearman_mag=float(rho_mag), recall_at_K=hits / Kn if Kn else None, K=Kn,
                 p_hyper=float(hypergeom.sf(hits - 1, 190, Kn, Kn)) if Kn else None, size_ratio=float(p @ e / (e @ e)),
                 sign_agree_S=float(np.mean(np.sign(p[S]) == np.sign(e[S]))) if Kn else None,
                 withinR_auroc=auroc(-p, inR), withinR_in_15_most_negative=int(inR[np.argsort(p)[:15]].sum()))
        R["methods"][bg][m] = d
for m, bp in blockpred.items():
    refkey = "ref0" if m == "Hpar_base" else "ref1" if m == "Hpar_inst" else "avg"
    R["blocks"][m] = {t: dict(pred=float(bp[t]), meas=float(BT[t][refkey]), ratio=float(bp[t] / BT[t][refkey]), sign_ok=bool(np.sign(bp[t]) == np.sign(BT[t][refkey]))) for t in bp}
# ---------------- engine gates
V = val["values"]; pan = {t: y[ei[t]] for t in V if t in ei}
R["gates"]["G1_values"] = dict(max_abs_diff=float(max(abs(V[t] - pan[t]) for t in pan)), passed=bool(max(abs(V[t] - pan[t]) for t in pan) <= 0.08))
gc = val["grad_check"]; R["gates"]["G2_grad"] = dict(checks=gc, passed=bool(all(abs(a - b) <= 0.05 * abs(a) + 0.01 for a, b in gc.values())))
Hb = L("par_base")["H"][:20][:, pidx]; asy = np.array([abs(Hb[a, b] - Hb[b, a]) / max((abs(Hb[a, b]) + abs(Hb[b, a])) / 2, 1e-9) for a, b in pairs])
R["gates"]["G3_symmetry"] = dict(median_rel_asym=float(np.median(asy)), passed=bool(np.median(asy) <= 0.10))
comp = {}
for bg, sgn, b0, end in (("base", 1, V["base|bg"], V["end_base"]), ("mid", 1, V["mid|bg"], V["end_mid"]), ("inst", -1, V["inst|bg"], V["end_inst"])):
    ig = sum(w * L(f"loc_{bg}_{k}")["g0"][pidx].sum() * sgn for k, w in enumerate(w8)); comp[bg] = [float(ig), float(end - b0)]
comp["global"] = [float(sum(w * d["g0"].sum() for w, d in zip(w8, glob8))), float(V["inst|bg"] - V["base|bg"])]
R["gates"]["G4_completeness"] = dict(paths=comp, passed=bool(all(abs(a - b) <= 0.05 * abs(b) for a, b in comp.values())))
R["gates"]["V5_quadrature"] = dict(spearman_GL8_GL4=float(spearmanr(IHg, IHg4).correlation),
                                   block_rel_diff={t: float(abs(blockpred["IH_global"][t] - blockpred["IH_global_GL4"][t]) / abs(blockpred["IH_global"][t])) for t in blockpred["IH_global"]})
# ---------------- verdict (pre-stated rule; primary = IH_local in base for pairs, IH_global for blocks)
def verdict(m, blk="IH_global"):
    d = R["methods"]["base"][m]; b = R["blocks"][blk]
    ok_blk = all(b[t]["sign_ok"] and 0.5 <= b[t]["ratio"] <= 2 for t in ("ER", "lohi")); bad_blk = not all(b[t]["sign_ok"] for t in ("ER", "lohi"))
    see = d["spearman"] >= 0.6 and d["recall_at_K"] >= 0.6 and d["withinR_auroc"] >= 0.85 and ok_blk
    miss = d["spearman"] < 0.3 or d["recall_at_K"] < 0.3 or d["withinR_auroc"] < 0.7 or bad_blk
    return "SEE" if see else "MISS" if miss else "PARTIAL"
blkfor = {"IH_local": "IH_global", "PMH_local": "PMH_global", "IH_global": "IH_global", "PMH_global": "PMH_global", "Hpar": "Hpar_base", "GP": None, "REF_singles_curve": None}
R["verdict"] = {m: (verdict(m, blkfor[m]) if blkfor[m] else "pairs-only") for m in pred["base"]}
R["verdict"]["PRIMARY"] = R["verdict"]["IH_local"]
R["verdict"]["mid_note"] = "base only" if R["verdict"]["IH_local"] == "SEE" and R["methods"]["mid"]["IH_local"]["spearman"] < 0.3 else ""
R["all_gates_passed"] = all(R["gates"][g]["passed"] for g in ("G1_values", "G2_grad", "G3_symmetry", "G4_completeness"))
np.savez(os.path.join(out, "preds.npz"), **{f"{bg}__{m}": p for bg in pred for m, p in pred[bg].items()}, **{f"truth__{bg}": T[bg]["eps"] for bg in T})
json.dump(R, open(res_path, "w"), indent=1, default=float)
print(json.dumps(dict(verdict=R["verdict"], gates={g: R["gates"][g]["passed"] if "passed" in R["gates"][g] else R["gates"][g] for g in R["gates"]}), indent=1))
for bg in T:
    print(bg, "nS", R["truth"][bg]["nS"], "ceiling %.3f" % R["truth"][bg]["ceiling"])
    for m, d in R["methods"][bg].items(): print("  %-18s rho %.3f |rho| %.3f recall %s size %.2f R-auroc %.3f" % (m, d["spearman"], d["spearman_mag"], d["recall_at_K"], d["size_ratio"], d["withinR_auroc"]))
for m, b in R["blocks"].items(): print(m, {t: (round(x["pred"], 3), round(x["meas"], 3)) for t, x in b.items()})
