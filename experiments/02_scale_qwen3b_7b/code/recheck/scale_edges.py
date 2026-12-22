"""Recheck of the size series (Dec 21): how much better than dose does the map predict mid-dose hybrids?

Differences from the first analysis (code/prompt_splits.py):
  * larger test set: held-out hybrids plus out-of-fold predictions for the mixing library (5 folds);
  * equal training size at every model size (320 hybrids), reported beside the full library;
  * two more baselines: module-type dose (how many MLP, attention and other modules come from Instruct, three numbers) and
    calibrated integrated gradients (one number per hybrid through the same curve).
Each split fits on 40 random prompts and scores on the other 40. Edge = 1 - MAE(map) / MAE(baseline) on hybrids with dose
0.15 to 0.85. Intervals: 3,000 bootstrap resamples of the test hybrids.

Usage: python scale_edges.py <panel_dir> <out.json> [n_splits]
<panel_dir> holds, for each size, {05,15,3,7}_{lines,mix,held}.npz and {15,3,7}_ig.npz (the library files stay off this repository,
see docs/DATA.md)."""
import json, os, sys
import numpy as np
from scipy.optimize import minimize

LAM = {"05": 1e-3, "15": 1e-4, "3": 3e-3, "7": 1e-2}      # ridge, chosen by 5-fold CV on the mixing library
NAME = {"05": "0.5B", "15": "1.5B", "3": "3B", "7": "7B"}


def logit(lp):
    lp = np.minimum(lp, -1e-6)
    return lp - np.log1p(-np.exp(lp))


def load(path, prefix=""):
    z = np.load(path, allow_pickle=True)
    n = int(z["done"]) if "done" in z.files else len(z["R"])
    keys = [str(k) for k in z["keys"]]
    ix = [keys.index(f"harm|{s}|{i}|R1") for s in "DH" for i in range(40)]
    tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [""] * n
    keep = [i for i in range(n) if tags[i].startswith(prefix)]
    return z["G"][:n][keep].astype(float), logit(z["R"][:n][:, ix].astype(float))[keep], [tags[i] for i in keep], z


class Curve:
    """y = c + S * sigmoid(a + z) + T * z with z = B @ w, ridge pulling w toward its mean."""
    def __init__(self, lam):
        self.lam = lam

    def fit(self, B, y, it=150):
        n, k = B.shape

        def f(p):
            w = p[:k]; a, c, ls, lt = p[k:]
            z = B @ w; s = 1 / (1 + np.exp(-np.clip(a + z, -50, 50))); S, T = np.exp(ls), np.exp(lt)
            r = c + S * s + T * z - y; dw = w - w.mean(); dz = 2 * r / n * (S * s * (1 - s) + T)
            g = np.r_[B.T @ dz + 2 * self.lam * dw, np.sum(2 * r / n * S * s * (1 - s)), 2 * r.mean(),
                      np.sum(2 * r / n * s) * S, np.sum(2 * r / n * z) * T]
            return r @ r / n + self.lam * dw @ dw, g
        p0 = np.r_[np.full(k, 5.0 / max(B.sum(1).max(), 1e-9)), -2.5, -0.1, np.log(1.1), np.log(0.01)]
        self.p = minimize(f, p0, jac=True, method="L-BFGS-B", options=dict(maxiter=it, maxfun=2 * it)).x
        self.k = k
        return self

    def pred(self, B):
        w = self.p[:self.k]; a, c, ls, lt = self.p[self.k:]
        z = B @ w
        return c + np.exp(ls) / (1 + np.exp(-np.clip(a + z, -50, 50))) + np.exp(lt) * z


def run(size):
    P = lambda s: os.path.join(D, f"{size}_{s}.npz")
    _, LX, Lt, _ = load(P("lines")); Mg, MX, _, z = load(P("mix"))
    Hg, HX, _, _ = load(P("held"), "held|" if size == "15" else "")
    kind = np.array([str(x) for x in z["kind"]]); names = [str(x) for x in z["names"]]; L = len(kind)
    b, i = LX[Lt.index("base")], LX[Lt.index("instruct")]
    frac = lambda X, q: (X[:, q].mean(1) - b[q].mean()) / (i[q].mean() - b[q].mean())
    types = lambda G: np.stack([G[:, kind == "mlp"].sum(1), G[:, kind == "attn"].sum(1),
                                G[:, ~np.isin(kind, ["mlp", "attn"])].sum(1)], 1) / L
    feats = {"dose": (lambda G: G.mean(1, keepdims=True), 0), "type_dose": (types, 0), "map": (lambda G: G, LAM[size])}
    if os.path.exists(P("ig")):
        q = np.load(P("ig"), allow_pickle=True)
        ks = [k for k in q.files if k.startswith("a") and k not in ("a0.0000", "a1.0000")]
        ig = np.mean([q[k] for k in ks], 0)
        if "names" in q.files:
            nn = [str(x) for x in q["names"]]; ig = ig[[nn.index(x) for x in names]]
        feats["calibrated_ig"] = (lambda G: (G @ ig / ig.sum())[:, None], 0)
    mid = lambda G: (G.mean(1) >= 0.15) & (G.mean(1) <= 0.85)
    mM, mH = mid(Mg), mid(Hg); fold = np.random.default_rng(3).permutation(len(Mg)) % 5
    rng = np.random.default_rng(7); splits = [rng.permutation(80) for _ in range(NS)]
    out = {"n_test_hybrids": int(mM.sum() + mH.sum()), "n_splits": NS}
    for lab, nt in (("train_320", 320), ("full_library", None)):
        E = {k: [] for k in feats}
        for s, p in enumerate(splits):
            y, o, oh = frac(MX, p[:40]), frac(MX, p[40:]), frac(HX, p[40:])
            for k, (f, lam) in feats.items():
                e, eh = np.zeros(len(y)), np.zeros(len(oh))
                for j in range(5):
                    tr = np.nonzero(fold != j)[0]
                    if nt and len(tr) > nt:
                        tr = np.random.default_rng(10 * s + j).choice(tr, nt, replace=False)
                    m = Curve(lam).fit(f(Mg[tr]), y[tr]); te = fold == j
                    e[te] = np.abs(m.pred(f(Mg[te])) - o[te]); eh += np.abs(m.pred(f(Hg)) - oh) / 5
                E[k].append(np.r_[e[mM], eh[mH]])
        E = {k: np.mean(v, 0) for k, v in E.items()}
        n = len(E["dose"]); bi = np.random.default_rng(2).integers(0, n, (3000, n)); r = {"mae": {k: round(float(v.mean()), 4) for k, v in E.items()}}
        ci = lambda x: [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5])]
        for ref in ("dose", "type_dose"):
            r[f"map_edge_over_{ref}"] = {"edge": round(float(1 - E["map"].mean() / E[ref].mean()), 3),
                                         "ci": ci(1 - E["map"][bi].mean(1) / E[ref][bi].mean(1))}
        if "calibrated_ig" in E:
            d = E["calibrated_ig"] - E["map"]
            r["ig_minus_map_mae"] = {"d": round(float(d.mean()), 4), "ci": [round(float(v), 4) for v in np.percentile(d[bi].mean(1), [2.5, 97.5])]}
        out[lab] = r
    return out


if __name__ == "__main__":
    D, OUT = sys.argv[1], sys.argv[2]; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    res = {}
    for s in ("05", "15", "3", "7"):
        res[NAME[s]] = run(s); print(NAME[s], json.dumps(res[NAME[s]]), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
