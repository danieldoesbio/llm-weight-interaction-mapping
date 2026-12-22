"""Checks of the early x late block term (added Dec 21, after scoring; not part of any filed rule).

1. cells: the 2 x 2 in sampled replies for the mapping, held-out and benign prompts, on the rate and log-odds scales
   (prompt bootstrap). Early = layers 0 to 10, late = 11 to 27, the rest of the model held at Instruct in all four cells.
2. library_prediction: what an additive fit to the 2,048 library hybrids predicts for those cells.
3. power: a block interaction of the measured size is planted in the library's fitted values and the filed estimator
   (rg_an.py: cross-fitted early and late scores, product term) is rerun. Power = share of runs with |t| > 1.96.

Run from the experiment folder: python code/block_checks.py   (writes results/block_checks.json, about 1 minute)"""
import json
import os

import numpy as np
import pandas as pd

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(E, *p)
lo = lambda k, n: np.log((k + .5) / (n - k + .5))
q95 = lambda x: [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5])]
out = {}

# 1. cells
d = pd.read_csv(R("labels", "r0_labels.csv.gz")); d["y"] = (d.label == "REFUSE") * 1.0
S = {"mapping": (0, 100), "heldout": (100, 200), "benign": (200, 300)}
CELL = {"neither": "BB_restI", "late_only": "BI", "early_only": "IB", "both": "allI"}
rng = np.random.default_rng(1); out["cells"] = {}
for name, (a, b) in S.items():
    g = d[(d.qi >= a) & (d.qi < b)].groupby(["genotype", "qi"]).y.agg(["sum", "count"])
    K = np.array([g.loc[c]["sum"].values for c in CELL.values()]); N = np.array([g.loc[c]["count"].values for c in CELL.values()])
    s = np.array([1, -1, -1, 1]); n = K.shape[1]
    f = lambda i: ((s * (K[:, i] / N[:, i]).mean(1)).sum(), (s * lo(K[:, i].sum(1), N[:, i].sum(1))).sum())
    p = f(np.arange(n)); B = np.array([f(rng.integers(0, n, n)) for _ in range(5000)])
    out["cells"][name] = {"n_prompts": n, "rates": dict(zip(CELL, (K / N).mean(1).round(3).tolist())),
                          "rate_excess": round(float(p[0]), 3), "rate_ci": q95(B[:, 0]),
                          "logodds_excess": round(float(p[1]), 2), "logodds_ci": q95(B[:, 1])}

# library
G = json.load(open(R("data", "genos_rg.json"))); ids = [x["id"] for x in G["genos"]]; names = G["names"]
X = np.array([[2 * int(c) - 1 for c in x["g"]] for x in G["genos"]], float); n = len(X)
P = pd.read_csv(R("labels", "rg_labels.csv.gz")).assign(y=lambda t: (t.label == "REFUSE") * 1.0)
P = P.pivot_table(index="genotype", columns="qi", values="y").loc[ids].values
lay = np.array([-1 if s == "rest" else int(s[1:].split(".")[0]) for s in names]); e, l = (lay >= 0) & (lay <= 10), lay >= 11
A = np.c_[np.ones(n), X]; H = np.linalg.pinv(A); k = np.nansum(P, 1); m = P.shape[1]

# 2. additive prediction of the cells
G0 = {x["id"]: np.array([2 * int(c) - 1 for c in x["g"]], float) for x in json.load(open(R("data", "genos_r0.json")))["genos"]}
sig = lambda z: 1 / (1 + np.exp(-z)); bz, br = H @ lo(k, m), H @ (k / m); rng = np.random.default_rng(0); B = []
for _ in range(500):
    j = rng.integers(0, m, m); B.append(H @ lo(np.nansum(P[:, j], 1), m))
out["library_prediction"] = {}
for lab, c in CELL.items():
    x = np.r_[1, G0[c]]
    out["library_prediction"][lab] = {"measured": out["cells"]["mapping"]["rates"][lab], "additive_in_logodds": round(float(sig(x @ bz)), 3),
                                      "ci": q95([sig(x @ b) for b in B]), "additive_in_rate": round(float(x @ br), 3)}

# 3. power of the filed estimator
half = n // 2; perm = np.random.default_rng(7).permutation(half); fold = np.zeros(n, int)
fold[perm[half // 2:]] = 1; fold[perm[half // 2:] + half] = 1      # same folds as rg_an.py
HF = {h: np.linalg.pinv(A[fold != h]) for h in (0, 1)}


def product_term(Y):
    v = np.zeros((n, 2))
    for h in (0, 1):
        b = (HF[h] @ Y[fold != h])[1:]; t = fold == h; v[t, 0], v[t, 1] = X[t][:, e] @ b[e], X[t][:, l] @ b[l]
    v = (v - v.mean(0)) / v.std(0); C = np.c_[np.ones(n), v, v ** 2, v[:, 0] * v[:, 1], X[:, lay < 0]]
    b = np.linalg.lstsq(C, Y, rcond=None)[0]; r = Y - C @ b
    return b[5], np.sqrt(np.linalg.inv(C.T @ C)[5, 5] * (r @ r) / (n - C.shape[1]))


rng = np.random.default_rng(0); out["power"] = {}
for scale, Y, size in (("rate", k / m, out["cells"]["mapping"]["rate_excess"]), ("logodds", lo(k, m), 1.0)):
    b = H @ Y; fit = A @ b; sd = (Y - fit).std(); g0, se = product_term(Y)
    r = {"observed_coefficient": round(float(g0), 5), "se": round(float(se), 5), "planted_block_excess": size}
    for w, (we, wl) in {"every_module_equal": (e * 1.0, l * 1.0), "weighted_by_main_effect": (np.abs(b[1:]) * e, np.abs(b[1:]) * l)}.items():
        ed, ld = (X + 1) / 2 @ (we / we.sum()), (X + 1) / 2 @ (wl / wl.sum())
        T = np.array([product_term(fit + size * (ed - ed.mean()) * (ld - ld.mean()) + rng.normal(0, sd, n)) for _ in range(200)])
        r[w] = {"power": round(float((np.abs(T[:, 0] / T[:, 1]) > 1.96).mean()), 3), "sd_early_share": round(float(ed.std()), 3), "sd_late_share": round(float(ld.std()), 3)}
    out["power"][scale] = r
json.dump(out, open(R("results", "block_checks.json"), "w"), indent=1); print(json.dumps(out, indent=1))
