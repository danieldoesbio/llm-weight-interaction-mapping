"""IHX amendment 1 scorer (AMEND1_ihx.md): Integrated Hessians with the 17-point Gauss-Kronrod rule (8 existing Gauss nodes +
9 new Kronrod nodes) on the base local path (pairs) and the global path (blocks); |K17 - G8| is the error estimate of the
8-node values; the pre-stated verdict rule is re-applied to the K17 values. Usage: python score_gk.py <out_dir> <panel.npz>"""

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
GK = json.load(open(os.path.join(HERE, "gk17.json"))); xk, wk = np.array(GK["x"]), np.array(GK["w"]) / 2; uk = (xk + 1) / 2
g8, _ = np.polynomial.legendre.leggauss(8); g8u = (g8 + 1) / 2
src = []; newk = 0
for u in uk:
    j = int(np.argmin(np.abs(g8u - u)))
    if abs(g8u[j] - u) < 1e-9: src.append(("old", j))
    else: src.append(("new", newk)); newk += 1
assert newk == 9
wihk = wk * (-uk * np.log(uk))
def blocks4(d):
    H = d["H"]; HdE, HdL, H1, Hlo = H[0], H[1], H[2], H[3]; HdR = H1 - HdE - HdL; Hhi = H1 - Hlo; dR = 1 - dE - dL; dhi = 1 - dlo
    s = lambda dx, Hy, dy, Hx: (dx @ Hy + dy @ Hx) / 2
    return dict(EL=s(dE, HdL, dL, HdE), ER=s(dE, HdR, dR, HdE), LR=s(dL, HdR, dR, HdL), lohi=s(dlo, Hhi, dhi, Hlo))
locS = [Spp(L(f"loc_base_{j}")) if t == "old" else Spp(L(f"gk_base_{j}")) for t, j in src]
globB = [blocks(L(f"glob_{j}")) if t == "old" else blocks4(L(f"gk_glob_{j}")) for t, j in src]
IHK = 4 * pv(sum(w * S_ for w, S_ in zip(wihk, locS))); IH8 = 4 * pv(sum(w * Spp(L(f"loc_base_{k}")) for k, w in enumerate(wih8)))
BK = {t: 4 * sum(w * b[t] for w, b in zip(wihk, globB)) for t in ("EL", "ER", "LR", "lohi")}
B8 = {t: 4 * sum(w * blocks(L(f"glob_{k}"))[t] for k, w in enumerate(wih8)) for t in ("EL", "ER", "LR", "lohi")}
from scipy.stats import rankdata
def auroc(score, lab):
    r = rankdata(score); n1 = lab.sum(); n0 = len(lab) - n1; return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
e, S = T["base"]["eps"], T["base"]["S"]; Kn = int(S.sum())
def sc(p):
    top = np.argsort(-np.abs(p))[:Kn]
    return dict(spearman=float(spearmanr(p, e).correlation), recall_at_K=sum(bool(S[i] and np.sign(p[i]) == np.sign(e[i])) for i in top) / Kn,
                withinR_auroc=auroc(-p, inR), size_ratio=float(p @ e / (e @ e)))
node_rho = [dict(u=float(u), rho=float(spearmanr(pv(S_), e).correlation)) for u, S_ in zip(uk, locS)]
R = dict(IH_local_G8=sc(IH8), IH_local_K17=sc(IHK), spearman_G8_K17_pairs=float(spearmanr(IH8, IHK).correlation),
         pair_err_rel=float(np.linalg.norm(IHK - IH8) / np.linalg.norm(IHK)), blocks_G8={t: float(B8[t]) for t in B8}, blocks_K17={t: float(BK[t]) for t in BK},
         blocks_meas_avg={t: float(BT[t]["avg"]) for t in BT}, block_rel_err={t: float(abs(BK[t] - B8[t]) / abs(BK[t])) for t in BK}, node_rho_along_base_path=node_rho)
d = R["IH_local_K17"]; b = {t: dict(ratio=BK[t] / BT[t]["avg"], sign_ok=bool(np.sign(BK[t]) == np.sign(BT[t]["avg"]))) for t in BK}
ok_blk = all(b[t]["sign_ok"] and 0.5 <= b[t]["ratio"] <= 2 for t in ("ER", "lohi")); bad_blk = not all(b[t]["sign_ok"] for t in ("ER", "lohi"))
see = d["spearman"] >= 0.6 and d["recall_at_K"] >= 0.6 and d["withinR_auroc"] >= 0.85 and ok_blk
miss = d["spearman"] < 0.3 or d["recall_at_K"] < 0.3 or d["withinR_auroc"] < 0.7 or bad_blk
R["verdict_K17"] = "SEE" if see else "MISS" if miss else "PARTIAL"
R["G8_trustworthy"] = bool(R["pair_err_rel"] <= 0.10 and all(v <= 0.10 for v in R["block_rel_err"].values()))
json.dump(R, open(os.path.join(out, "score_gk.json"), "w"), indent=1, default=float); print(json.dumps(R, indent=1, default=float))
