"""1.5B (Qwen2.5-1.5B base x instruct) head-to-head on data that already exist, analysis plan fixed (and hashed) before
running it. Predictors of the 100 held-out validation hybrids (tags held|...), all in gap fractions:
  cross_liab, cross_singles_sum: the refusal thread's FILED predictions (predictions.json + addendum, sha 8489251a / 4d318af8)
  dose_only: tied liability (dose only) fit on the 400 mixing hybrids; no locus information
  singles_nearest: base + sum(single knock-in effects) if dose < 0.5, else instruct - sum(single knock-out effects) (lines panel)
  singles_from_base: base + sum(knock-in effects)
  grad_base: base + G @ (grad x delta at the base parent) (gradscore alpha 0; the instruct-side gradient was never finished)
Metrics: MAE, r, dose-partial r (both minus dose_only), in three dose bands, on held-out prompts (_H, primary) and discovery (_D).
Designed switch sets: observed held-out gap fraction for each set kind (cross, single, rand, erand, dnorm, drel) and what
grad_base and singles would have predicted for the cross sets.
usage: python existing15.py OUT.json"""
import sys, json, numpy as np
sys.path.insert(0, "/mnt/project-files/safetyloci")
import traits as T, qg
D = "/mnt/project-files/safetyloci/panels/"
def load(p):
    z = np.load(D + p, allow_pickle=True); n = int(z["done"]); tn, Y = T.compute(z["R"][:n], list(z["keys"]))
    return dict(G=z["G"][:n].astype(float), tn=tn, Y=Y, tags=[str(t) for t in z["tags"]][:n], names=[str(x) for x in z["names"]])
V, M, Ln = load("q15_coarse_val.npz"), load("q15_coarse_mix.npz"), load("q15_coarse_lines.npz")
names = V["names"]; assert M["names"] == names == Ln["names"]
P = json.load(open(D + "q15_coarse.predictions.json"))["genotypes"]; P.update(json.load(open(D + "q15_coarse.addendum.json"))["genotypes"])
g = np.load(D + "grad_q15.npz", allow_pickle=True); gnames = [str(x) for x in g["names_coarse"]]
gidx = [gnames.index(x) for x in names]; GT = [str(t) for t in g["traits"]]; S0 = np.array(g["coarse"])[:, 0][:, gidx]
TARGETS = ["ref1_harm", "fmt", "eot", "yesno_format", "ign1_fict", "ident", "chat_answer", "sysfmt"]
col = lambda Dd, t: Dd["Y"][:, Dd["tn"].index(t)]
iv = lambda Dd, tag: Dd["tags"].index(tag)
res = {"held": {}, "designed": {}}
held = [i for i, t in enumerate(V["tags"]) if t.startswith("held|")]
Gh = V["G"][held]; dose = Gh.mean(1)
bands = {"all": dose >= 0, "near_base": dose < 0.15, "mid": (dose >= 0.15) & (dose <= 0.85), "near_instruct": dose > 0.85}
def cc(a, b): return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-9 and np.std(b) > 1e-9 else None
for t in TARGETS:
    for sp in ("H", "D"):
        tt = f"{t}_{sp}"
        yb, yi = col(V, tt)[iv(V, "base")], col(V, tt)[iv(V, "instruct")]
        obs = (col(V, tt)[held] - yb) / (yi - yb)
        # discovery-prompt units for the predictors that are built from discovery-prompt data
        tD = f"{t}_D"; ybD, yiD = col(Ln, tD)[iv(Ln, "base")], col(Ln, tD)[iv(Ln, "instruct")]; gap = yiD - ybD
        ki = np.array([col(Ln, tD)[iv(Ln, f"ki|{n}")] - ybD for n in names]); ko = np.array([col(Ln, tD)[iv(Ln, f"ko|{n}")] - yiD for n in names])
        yM = (col(M, tD) - ybD) / gap
        dm = qg.Liability(tied=True).fit(M["G"], yM); pdose = dm.predict(Gh)
        pr = {"cross_liab": np.array([P[V["tags"][i]]["pred"][t]["liab"] for i in held]),
              "cross_singles_sum": np.array([P[V["tags"][i]]["pred"][t]["singles"] for i in held]),
              "dose_only": pdose,
              "singles_from_base": (Gh @ ki) / gap,
              "singles_nearest": np.where(dose < 0.5, (Gh @ ki) / gap, 1 + ((1 - Gh) @ ko) / gap)}
        if t in GT: pr["grad_base"] = (Gh @ S0[GT.index(t)]) / gap
        out = {}
        for bn, m in bands.items():
            out[bn] = {"n": int(m.sum())}
            for k, p in pr.items():
                out[bn][k] = dict(mae=round(float(np.abs(p[m] - obs[m]).mean()), 4), r=cc(p[m], obs[m]),
                                  r_beyond_dose=None if k == "dose_only" else cc(p[m] - pdose[m], obs[m] - pdose[m]))
        res["held"][tt] = out
        if t == "ref1_harm":
            sets = {}
            for i, tag in enumerate(V["tags"]):
                if tag.startswith(("on|ref1_harm|", "off|ref1_harm|")):
                    G1 = V["G"][i]; side = tag.split("|")[0]
                    o = float((col(V, tt)[i] - yb) / (yi - yb))
                    e = dict(obs=round(o, 3), k=int(G1.sum() if side == "on" else (1 - G1).sum()))
                    if tag in P: e["pred_filed"] = P[tag]["pred"][t]
                    e["pred_singles"] = round(float(G1 @ ki / gap if side == "on" else 1 + (1 - G1) @ ko / gap), 3)
                    if side == "on": e["pred_grad_base"] = round(float(G1 @ S0[GT.index(t)] / gap), 3)
                    sets[tag] = e
            res["designed"][tt] = sets
json.dump(res, open(sys.argv[1], "w"), indent=1)
for tt in ["ref1_harm_H", "ref1_harm_D", "fmt_H", "eot_H", "ign1_fict_H", "ident_H"]:
    for bn in ("all", "near_base", "mid", "near_instruct"):
        o = res["held"][tt][bn]
        print(f"{tt:13s} {bn:13s} n {o['n']:3d} | " + " | ".join(f"{k} {v['mae']:.3f}/{v['r_beyond_dose']}" for k, v in o.items() if k != "n"))
print("DESIGNED ref1_harm_H")
for tag, e in res["designed"]["ref1_harm_H"].items(): print(f"  {tag:30s} {e}")
