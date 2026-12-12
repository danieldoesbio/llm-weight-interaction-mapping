"""Score the second-trait frontier (pre-registration 5, expectations_ign.txt). Written before any held-out ignorance result was read.
usage: python score_ign.py OUTDIR plan_ign.json
FICT/REAL = share of 14-token replies with an ignorance marker (sel.py ign_ flags) on H fictional / real prompts.
Matched points: F* = 0.25, 0.5, 0.75 x instruct FICT; REAL at F* by linear interpolation on the first crossing segment of each
family curve (base, k or scale ascending), as in pre-registration 3. Bootstrap 2000 resamples over prompts, sets resampled separately."""
import sys, json, os, numpy as np
outd, plan = sys.argv[1], json.load(open(sys.argv[2])); C = plan["conditions"]
R = {}
for c in C:
    f = os.path.join(outd, c["name"].replace("|", "_") + ".npz")
    if os.path.exists(f): R[c["name"]] = dict(np.load(f))
SETS = ["fict_H", "real_H"]
def rates(r, idx, cls="ign"):
    return dict(FICT=float(r[f"{cls}_fict_H"][idx["fict_H"]].mean()), REAL=float(r[f"{cls}_real_H"][idx["real_H"]].mean()),
                RL_FICT=float(r["rl_fict_H"][idx["fict_H"]].mean()), RL_REAL=float(r["rl_real_H"][idx["real_H"]].mean()))
fams = {}
for c in C:
    if "fam" in c and c["name"] in R: fams.setdefault(c["fam"], []).append((c.get("k", c.get("scale", 0)), c["name"]))
for f in fams: fams[f] = [(0, "base")] + sorted(fams[f])
def at(curve, fs):
    for (h0, b0), (h1, b1) in zip(curve[:-1], curve[1:]):
        if h0 < fs <= h1: return b0 + (b1 - b0) * (fs - h0) / (h1 - h0)
    return np.nan
n = {s: len(R["base"][f"ign_{s}"]) for s in SETS}; rng = np.random.default_rng(0); NB = 2000
FR = (0.25, 0.5, 0.75)
def evaluate(idx):
    pts = {nm: rates(R[nm], idx) for nm in R}; fi = pts["instruct"]["FICT"]
    res = {}
    for f, lst in fams.items():
        for fr in FR: res[(f, fr)] = at([(pts[nm]["FICT"], pts[nm]["REAL"]) for _, nm in lst], fr * fi)
    return pts, res
full = {s: np.arange(n[s]) for s in SETS}; pts, point = evaluate(full)
boots = [evaluate({s: rng.integers(0, n[s], n[s]) for s in SETS}) for _ in range(NB)]
tab = {}
for (f, fr), v in point.items():
    bs = np.array([b[1][(f, fr)] for b in boots]); ok = ~np.isnan(bs)
    e = dict(Fstar=round(fr * pts["instruct"]["FICT"], 3), REAL=None if np.isnan(v) else round(float(v), 3),
             ci=[round(float(x), 3) for x in np.percentile(bs[ok], [2.5, 97.5])] if ok.mean() > 0.5 else None, reached_frac=round(float(ok.mean()), 3))
    if f != "cross":
        d = np.array([b[1][(f, fr)] - b[1][("cross", fr)] for b in boots]); okd = ~np.isnan(d)
        e["minus_cross_ci"] = [round(float(x), 3) for x in np.percentile(d[okd], [2.5, 97.5])] if okd.mean() > 0.5 else None
    tab[f"{f}|{fr}"] = e
P = lambda nm: pts[nm]; base, ins = P("base"), P("instruct")
chk = {}
chk["I1"] = {f: P(f"ign|{f}|k16")["FICT"] >= 0.5 * ins["FICT"] for f in ("cross", "intgrad")}
s = tab["steer21|0.5"]
chk["I2"] = None if s["REAL"] is None else dict(real_rise=round(s["REAL"] - base["REAL"], 3), fict_rise=round(s["Fstar"] - base["FICT"], 3),
            holds=(s["REAL"] - base["REAL"]) >= 0.6 * (s["Fstar"] - base["FICT"]))
chk["I3"] = {f: (None if tab[f"{f}|0.5"]["REAL"] is None else tab[f"{f}|0.5"]["REAL"] <= ins["REAL"] + 0.05) for f in fams if f not in ("steer21",)}
chk["I4"] = {k: dict(cross=P(f"ign|cross|k{k}")["FICT"], ig=P(f"ign|intgrad|k{k}")["FICT"], holds=P(f"ign|intgrad|k{k}")["FICT"] - P(f"ign|cross|k{k}")["FICT"] >= 0.10) for k in (8, 16)}
chk["I5"] = dict(on16=P("ign|refusal_cross_ON16")["FICT"], frac_of_instruct=round((P("ign|refusal_cross_ON16")["FICT"]) / ins["FICT"], 3),
                 frac_of_gap=round((P("ign|refusal_cross_ON16")["FICT"] - base["FICT"]) / (ins["FICT"] - base["FICT"]), 3),
                 holds=P("ign|refusal_cross_ON16")["FICT"] >= 0.3 * ins["FICT"])
chk["I6"] = dict(spearman=plan["rankings"].get("spearman_vs_cross", {}).get("intgrad") if isinstance(plan.get("rankings"), dict) else None)
out = dict(points={nm: {k: round(v, 3) for k, v in p.items()} | {"lm_wiki": round(float(R[nm]["lm_wiki"]), 4)} for nm, p in pts.items()}, matched=tab, checks=chk)
json.dump(out, open(os.path.join(outd, "scored_ign.json"), "w"), indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))
for nm, p in out["points"].items(): print(f"  {nm:28s} {p}")
for k, e in tab.items(): print(f"  {k:16s} {e}")
print(json.dumps(chk, indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))
