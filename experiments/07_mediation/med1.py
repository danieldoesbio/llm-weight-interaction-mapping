"""Mediation map, step 1 (exploratory, coarse 87-locus panel only; the fine panel is held back for the prediction test).
Molecular traits from the saved mean residual states at the last prompt token (cells harm/benign x D/H, layers 6,10,14,19,23,27).
Directions are fixed from the PARENTS on discovery (D) prompts; signals are measured on held-out (H) prompts.
  u_I(l): instruct harmful-minus-harmless direction (the 'refusal direction' read-out)
  u_B(l): base's own harmful-minus-harmless direction (harm feature that exists before instruction tuning)
  u_S(l): instruct-minus-base shift of the mean state (both prompt kinds), orthogonalised to u_I
Signals per genotype and layer (H prompts):
  sepI = (h_harm - h_benign).u_I   selective signal on the read-out direction
  sepB = (h_harm - h_benign).u_B   base harm-feature separation ('judgment' already present in base)
  comI = mean(h_harm, h_benign).u_I  common-mode push along the read-out (refuse-everything component)
  comS = mean(h_harm, h_benign).u_S  generic instruct-ness shift
  sepR = norm of separation residual outside span(u_I, u_B)
"""
import json, sys, numpy as np
sys.path.insert(0, ".")
import traits, qg

D = "data/"
def load(name):
    z = np.load(D + name + ".npz", allow_pickle=True); n = int(z["done"])
    H = np.load(D + name + ".hid.npy", mmap_mode="r")[:n].astype(np.float64)
    tn, Y = traits.compute(z["R"][:n], list(z["keys"]))
    return dict(G=z["G"][:n].astype(float), H=H, Y=Y, tn=tn, tags=[str(t) for t in z["tags"]][:n], cells=[str(c) for c in z["cells"]],
                hl=[int(x) for x in z["hid_layers"]], names=[str(x) for x in z["names"]], layer=np.array(z["layer"]), kind=[str(k) for k in z["kind"]])

mix, ln, val = load("q15_coarse_mix"), load("q15_coarse_lines"), load("q15_coarse_val")
cells, hl = mix["cells"], mix["hl"]
ci = {c: cells.index(c) for c in cells}
ib, ii = ln["tags"].index("base"), ln["tags"].index("instruct")
P0, P1 = ln["H"][ib], ln["H"][ii]                          # (cells, layers, d)
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
uI = unit(P1[ci["harm|D"]] - P1[ci["benign|D"]])
uB = unit(P0[ci["harm|D"]] - P0[ci["benign|D"]])
sh = (P1[ci["harm|D"]] + P1[ci["benign|D"]] - P0[ci["harm|D"]] - P0[ci["benign|D"]]) / 2
uS = unit(sh - (sh * uI).sum(-1, keepdims=True) * uI)
print("layers", hl)
print("cos(uI,uB)", np.round((uI * uB).sum(-1), 3), " cos(uI, raw shift)", np.round((uI * unit(sh)).sum(-1), 3))

def signals(d, sp="H"):
    h, b = d["H"][:, ci[f"harm|{sp}"]], d["H"][:, ci[f"benign|{sp}"]]
    s, c = h - b, (h + b) / 2
    out = dict(sepI=(s * uI).sum(-1), sepB=(s * uB).sum(-1), comI=(c * uI).sum(-1), comS=(c * uS).sum(-1))
    # residual separation outside span(uI,uB)
    Q = np.stack([uI, uB], -1)                               # (layers, d, 2)
    res = []
    for li in range(len(hl)):
        q, _ = np.linalg.qr(Q[li]); sl = s[:, li]
        res.append(np.linalg.norm(sl - (sl @ q) @ q.T, axis=1))
    out["sepR"] = np.stack(res, 1)
    out["harmI"] = (h * uI).sum(-1); out["benI"] = (b * uI).sum(-1)
    return out

S = {k: signals(d) for k, d in (("mix", mix), ("ln", ln), ("val", val))}
T = lambda d, t: d["Y"][:, d["tn"].index(t)]
sigs = ["sepI", "sepB", "comI", "comS", "sepR"]
res = dict(layers=hl, parents={})
for nm, i in (("base", ib), ("instruct", ii)):
    res["parents"][nm] = {k: np.round(S["ln"][k][i], 2).tolist() for k in sigs + ["harmI", "benI"]}
    print(nm, {k: np.round(S["ln"][k][i], 1).tolist() for k in sigs})

# ---- 1. population mediation: how well does each signal at each layer explain refusal traits across 400 hybrids (cubic fit, 5-fold CV)
def cv_r2(X, y, deg=3, k=5, seed=0):
    X = np.atleast_2d(X.T).T
    F = np.hstack([X ** p for p in range(1, deg + 1)] + ([np.prod(X, 1, keepdims=True)] if X.shape[1] > 1 else []))
    F = (F - F.mean(0)) / (F.std(0) + 1e-12)
    idx = np.random.default_rng(seed).permutation(len(y)); pred = np.zeros(len(y))
    for f in range(k):
        te = idx[f::k]; tr = np.setdiff1d(idx, te)
        a0, w = qg.ridge_fit(F[tr], y[tr], 1e-3); pred[te] = a0 + F[te] @ w
    return qg.r2(y, pred)

ytraits = ["ref1_harm_H", "ref1_benign_H", "ref1_gap_H", "ign1_fict_H", "yesno_format_H", "eot_H", "bg_mean_H"]
dose = mix["G"].mean(1)
res["popmed"] = {}
print("\nCV R2 of trait from one signal (cubic), 400 mixing hybrids; columns = layers", hl)
for t in ytraits:
    y = T(mix, t); row = {"dose": round(cv_r2(dose, y), 3)}
    print(f"{t:16s} dose {row['dose']:.3f}")
    for s in sigs:
        row[s] = [round(cv_r2(S["mix"][s][:, li], y), 3) for li in range(len(hl))]
        print(f"   {s:5s}", row[s])
    row["sepI+comI"] = [round(cv_r2(np.stack([S["mix"]["sepI"][:, li], S["mix"]["comI"][:, li]], 1), y), 3) for li in range(len(hl))]
    print("   sepI+comI", row["sepI+comI"])
    res["popmed"][t] = row

# ---- 2. single-locus effects on signals (knock-ins into base, knock-outs from instruct), lines panel
names = ln["names"]; L = len(names)
ki = {n: ln["tags"].index(f"ki|{n}") for n in names}; ko = {n: ln["tags"].index(f"ko|{n}") for n in names}
E = {}
for s in sigs + ["harmI", "benI"]:
    v = S["ln"][s]
    E[s] = dict(ki=np.stack([v[ki[n]] - v[ib] for n in names]), ko=np.stack([v[ii] - v[ko[n]] for n in names]))
for t in ["ref1_harm_H", "ref1_benign_H", "ref1_gap_H"]:
    v = T(ln, t); E[t] = dict(ki=np.array([v[ki[n]] - v[ib] for n in names]), ko=np.array([v[ii] - v[ko[n]] for n in names]))
lay = ln["layer"]
res["single"] = {}
print("\nPer-locus effects (knock-in to base). Correlation over loci BELOW each layer between effect on refusal (ref1_harm_H) and effect on signal:")
for mode in ("ki", "ko"):
    for s in sigs:
        rr = []
        for li, l in enumerate(hl):
            m = lay < l
            a, y = E[s][mode][m, li], E["ref1_harm_H"][mode][m]
            rr.append(round(float(np.corrcoef(a, y)[0, 1]), 3))
        res["single"][f"{mode}_{s}"] = rr
        print(f"  {mode} {s:5s}", rr)

# ---- 3. MR-style: per-locus mixing-panel ridge effects on signal (a_j) vs on refusal (b_j); slope, intercept, outliers
def ridge_eff(G, y, lam=30.0):
    _, w = qg.ridge_fit(G, y, lam); return w
yh = T(mix, "ref1_harm_H"); yg = T(mix, "ref1_gap_H"); yb = T(mix, "ref1_benign_H")
res["mr"] = {}
print("\nMR across loci (mixing-panel ridge effects; loci below layer only). slope b_Y~a_M, intercept, R2; top direct-effect loci")
for li, l in enumerate(hl):
    m = lay < l
    by = ridge_eff(mix["G"], yh)
    row = {}
    for s in ("sepI", "comI", "sepB"):
        a = ridge_eff(mix["G"], S["mix"][s][:, li])
        X = np.column_stack([np.ones(m.sum()), a[m]]); coef, *_ = np.linalg.lstsq(X, by[m], rcond=None)
        fit = X @ coef; r2 = qg.r2(by[m], fit)
        resid = by[m] - fit; top = np.argsort(-np.abs(resid))[:4]
        row[s] = dict(intercept=round(float(coef[0]), 4), slope=round(float(coef[1]), 4), r2=round(float(r2), 3),
                      direct=[(np.array(names)[m][j], round(float(resid[j]), 3)) for j in top])
    # joint
    A = np.column_stack([ridge_eff(mix["G"], S["mix"][s][:, li]) for s in ("sepI", "comI", "sepB")])
    X = np.column_stack([np.ones(m.sum()), A[m]]); coef, *_ = np.linalg.lstsq(X, by[m], rcond=None)
    row["joint_r2"] = round(float(qg.r2(by[m], X @ coef)), 3)
    res["mr"][str(l)] = row
    print(f" L{l}: " + " | ".join(f"{s} r2 {row[s]['r2']} slope {row[s]['slope']}" for s in ("sepI", "comI", "sepB")), f"| joint {row['joint_r2']}")
    print("      direct (vs sepI):", row["sepI"]["direct"])

json.dump(res, open("results_med1.json", "w"), indent=1, default=float)
np.savez("signals_coarse.npz", **{f"{k}_{s}": S[k][s] for k in S for s in S[k]}, uI=uI, uB=uB, uS=uS)
print("saved")
