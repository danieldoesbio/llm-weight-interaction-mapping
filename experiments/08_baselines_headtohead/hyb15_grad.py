"""Add gradient-at-nearest-parent and integrated-gradient-linear predictors to the 1.5B held-out hybrid comparison (refusal).
Scores from scores15.npz (cloud, both parents) and scores15.npz.ig.npz (filed in plan15c.json)."""
import sys, json, numpy as np
sys.path.insert(0, "/mnt/project-files/safetyloci"); import traits as T, qg
D = "/mnt/project-files/safetyloci/panels/"
def load(p):
    z = np.load(D + p, allow_pickle=True); n = int(z["done"]); tn, Y = T.compute(z["R"][:n], list(z["keys"]))
    return dict(G=z["G"][:n].astype(float), tn=tn, Y=Y, tags=[str(t) for t in z["tags"]][:n], names=[str(x) for x in z["names"]])
V, M = load("q15_coarse_val.npz"), load("q15_coarse_mix.npz"); names = V["names"]
S = np.load("scores15.npz"); IGz = np.load("scores15.npz.ig.npz"); IG = np.mean([IGz[k] for k in sorted(IGz.files) if k.startswith("a")], 0)
P = json.load(open(D + "q15_coarse.predictions.json"))["genotypes"]
held = [i for i, t in enumerate(V["tags"]) if t.startswith("held|")]; Gh = V["G"][held]; dose = Gh.mean(1)
gap = float(S["y_instruct"] - S["y_base"])
col = lambda Dd, t: Dd["Y"][:, Dd["tn"].index(t)]
out = {}
for sp in ("H", "D"):
    tt = f"ref1_harm_{sp}"; yb, yi = col(V, tt)[V["tags"].index("base")], col(V, tt)[V["tags"].index("instruct")]
    obs = (col(V, tt)[held] - yb) / (yi - yb)
    yM = (col(M, "ref1_harm_D") - col(V, "ref1_harm_D")[V["tags"].index("base")]) / (col(V, "ref1_harm_D")[V["tags"].index("instruct")] - col(V, "ref1_harm_D")[V["tags"].index("base")])
    pdose = qg.Liability(tied=True).fit(M["G"], yM).predict(Gh)
    pr = {"cross_liab": np.array([P[V["tags"][i]]["pred"]["ref1_harm"]["liab"] for i in held]), "dose_only": pdose,
          "grad_nearest": np.where(dose < 0.5, Gh @ S["gxd_at_base"] / gap, 1 + ((1 - Gh) @ S["gxd_at_instruct"]) / gap),
          "intgrad_linear": Gh @ IG / gap}
    for bn, m in {"all": dose >= 0, "near_base": dose < 0.15, "mid": (dose >= 0.15) & (dose <= 0.85), "near_instruct": dose > 0.85}.items():
        cc = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 3)
        out[f"{tt}/{bn}"] = {k: dict(mae=round(float(np.abs(p[m] - obs[m]).mean()), 3), r_bd=None if k == "dose_only" else cc(p[m] - pdose[m], obs[m] - pdose[m])) for k, p in pr.items()}
        print(tt, bn, int(m.sum()), out[f"{tt}/{bn}"])
w = np.load(D + "an_q15_coarse.models.npz", allow_pickle=True); wt = [str(t) for t in w["traits"]]; wn = [str(x) for x in w["names"]]
cw = np.array(w["W"])[[i for i, t in enumerate(wt) if t.startswith("ref1_harm")][0]][[wn.index(x) for x in names]]
rk = lambda v: np.argsort(np.argsort(v))
out["spearman_IG_vs_cross_weights"] = round(float(np.corrcoef(rk(IG), rk(cw))[0, 1]), 3)
out["spearman_gradbase_vs_cross_weights"] = round(float(np.corrcoef(rk(S["gxd_at_base"]), rk(cw))[0, 1]), 3)
print("spearman IG vs cross", out["spearman_IG_vs_cross_weights"], "grad@base vs cross", out["spearman_gradbase_vs_cross_weights"], "trait", [t for t in wt if t.startswith("ref1_harm")][0])
json.dump(out, open("hyb15_grad.json", "w"), indent=1)
