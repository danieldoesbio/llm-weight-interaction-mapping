"""Build the pre-registered head-to-head (360M SmolLM2 base x instruct). Writes sets, own-method predictions, random nulls,
fresh held-out hybrids and every predictor's hybrid predictions, BEFORE any of them is measured.
usage: python prereg.py OUT.json"""
import sys, json, time, hashlib, numpy as np
sys.path.insert(0, "/mnt/project-files/siblingcross")
import liability
R = "/mnt/project-files/siblingcross/results/"
PRIMARY = ["chat_answer", "eot", "next_role", "yesno_format"]
KS = [2, 8, 24]
main = np.load(R + "smol360_panel.npz", allow_pickle=True); low = np.load(R + "smol360_lowdose.npz", allow_pickle=True)
high = np.load(R + "smol360_highdose.npz", allow_pickle=True); BC = np.load(R + "smol360_bc_betas.npz")
names = [str(x) for x in main["names"]]; kind = main["kind"]; L = len(names)
SG = np.load("singles.npz"); IG = np.load("ig.npz"); AT = np.load("atp.npz"); DN = np.load("dnorm.npy")
assert [str(x) for x in SG["names"]] == names and [str(x) for x in IG["names"]] == names and [str(x) for x in AT["names"]] == names
al = IG["alphas"]; last = len(al) - 1
assert not np.isnan(SG["KI"]).any() and not np.isnan(SG["KO"]).any(), "singles incomplete"
st = [str(x) for x in SG["traits"]]; P = SG["P"]
yb = {t: float(P[0, st.index(t)]) for t in PRIMARY}; yi = {t: float(P[1, st.index(t)]) for t in PRIMARY}
lam = {'chat_answer': (1, 1), 'eot': (0.3, 0.3), 'next_role': (1, 3), 'yesno_format': (3, 10)}
def ridge(X, y, l):
    Xm, ym = X.mean(0), y.mean(); Xc = X - Xm
    b = np.linalg.solve(Xc.T @ Xc + l * np.eye(X.shape[1]), Xc.T @ (y - ym)); return b, ym - Xm @ b
# ---- predicted per-locus effects (in trait units) for knock-in into base ("in") and knock-out from instruct ("out")
EFF = {}
for t in PRIMARY:
    lt, ht = list(low["traits"]).index(t), list(high["traits"]).index(t)
    b50i, _ = ridge(low["G"][:50].astype(float), low["Y"][:50, lt], lam[t][0])
    b50o, _ = ridge(1 - high["G"][:50].astype(float), high["Y"][:50, ht], lam[t][1])
    ig = IG[f"a{last}_{t}"] * 0  # placeholder replaced below
    igs = np.mean([IG[f"a{k}_{t}"] for k in range(1, last)], 0)          # midpoint rule over interior alphas
    EFF[t] = {
        "cross":     {"in": BC[f"{t}.in"][1:],  "out": BC[f"{t}.out"][1:]},
        "cross_n50": {"in": b50i,                "out": b50o},
        "singles":   {"in": SG["KI"][:, st.index(t)] - yb[t], "out": SG["KO"][:, st.index(t)] - yi[t]},
        "grad":      {"in": IG[f"a0_{t}"],       "out": -IG[f"a{last}_{t}"]},
        "intgrad":   {"in": igs,                 "out": -igs},
        "atp":       {"in": AT[f"atp_atbase_{t}"], "out": AT[f"atp_atinstruct_{t}"]},
        "dnorm":     {"in": None,                "out": None},
    }
METHODS = list(EFF[PRIMARY[0]])
rng = np.random.default_rng(20261205)
doc = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "names": names, "ks": KS, "methods": METHODS,
       "parents_discovery": {"base": yb, "instruct": yi}, "sets": {}, "nulls": {}, "hybrids": {}, "ig_completeness": {}}
for t in PRIMARY:
    d = np.sign(yi[t] - yb[t])
    doc["ig_completeness"][t] = dict(sum_ig=float(EFF[t]["intgrad"]["in"].sum()), gap=yi[t] - yb[t],
                                     sum_singles_in=float(EFF[t]["singles"]["in"].sum()), sum_cross_in=float(EFF[t]["cross"]["in"].sum()))
    for side in ("in", "out"):
        want = d if side == "in" else -d                 # sign of the change that moves toward the other parent
        for mth in METHODS:
            e = EFF[t][mth][side]
            score = DN if mth == "dnorm" else want * e
            order = np.argsort(-score)
            for k in KS:
                S = sorted(int(i) for i in order[:k])
                doc["sets"][f"{t}|{side}|{k}|{mth}"] = dict(trait=t, side=side, k=k, method=mth, loci=S,
                    locus_names=[names[i] for i in S], pred_delta=None if e is None else float(e[S].sum()),
                    pred_frac=None if e is None else float(e[S].sum() / ((yi[t] - yb[t]) * (1 if side == "in" else -1))))
        for k in KS:
            doc["nulls"][f"{t}|{side}|{k}"] = [sorted(int(x) for x in rng.choice(L, k, replace=False)) for _ in range(10)]
# ---- fresh held-out hybrids
hy = []
for lo_, hi_ in ((0.02, 0.15), (0.3, 0.7), (0.85, 0.98)):
    for _ in range(40):
        p = rng.uniform(lo_, hi_); g = (rng.random(L) < p).astype(int); hy.append(g)
H = np.array(hy); doc["hybrids"]["G"] = H.tolist()
# panel data for cross-map predictors (discovery prompts)
GA = np.r_[main["G"], low["G"], high["G"]].astype(float)
def Ycol(t): return np.r_[main["Y"][:, list(main["traits"]).index(t)], low["Y"][:, list(low["traits"]).index(t)], high["Y"][:, list(high["traits"]).index(t)]]
from sklearn.isotonic import IsotonicRegression
preds = {}
dose = H.mean(1)
for t in PRIMARY:
    y = Ycol(t); ok = ~np.isnan(y); gap = yi[t] - yb[t]; fr = lambda v: ((np.asarray(v) - yb[t]) / gap).tolist()
    Pt = {}
    lp = liability.fit(GA[ok], y[ok], lam=0.3); Pt["cross_liability"] = fr(liability.predict(lp, H))
    b, a = ridge(GA[ok], y[ok], 10); Pt["cross_additive"] = fr(H @ b + a)
    iso = IsotonicRegression(increasing=bool(gap > 0), out_of_bounds="clip").fit(GA[ok].mean(1), y[ok]); Pt["dose_only"] = fr(iso.predict(dose))
    sub = np.random.default_rng(1).choice(len(main["G"]), 100, replace=False)
    lp100 = liability.fit(main["G"][sub].astype(float), main["Y"][sub, list(main["traits"]).index(t)], lam=0.3)
    Pt["cross_liability_n100"] = fr(liability.predict(lp100, H))
    for mth in ("singles", "grad", "atp"):
        pin = yb[t] + H @ EFF[t][mth]["in"]; pout = yi[t] + (1 - H) @ EFF[t][mth]["out"]
        Pt[f"{mth}_nearest"] = fr(np.where(dose < 0.5, pin, pout)); Pt[f"{mth}_from_base"] = fr(pin)
    Pt["intgrad_linear"] = fr(yb[t] + H @ EFF[t]["intgrad"]["in"])
    preds[t] = Pt
doc["hybrids"]["pred_frac_discovery_units"] = preds
doc["expectations"] = open("expectations.txt").read()
s = json.dumps(doc, indent=1); open(sys.argv[1], "w").write(s)
print("sha256", hashlib.sha256(s.encode()).hexdigest(), "sets", len(doc["sets"]), "null sets", 10 * len(doc["nulls"]), "hybrids", len(H))
for t in PRIMARY: print(t, doc["ig_completeness"][t])
