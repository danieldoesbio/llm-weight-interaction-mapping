"""Score pre-registration 1 (prereg_360m.json) against held-out measurements (meas_360m.json)."""
import json, sys, numpy as np
P = json.load(open(sys.argv[1])); M = json.load(open(sys.argv[2])); out = sys.argv[3]
TN = M["traits"]; lab = M["label2key"]; run = lambda l: np.array(M["runs"][lab[l]])
PR = ["chat_answer", "eot", "next_role", "yesno_format"]
yb, yi = run("base"), run("instruct"); ti = {t: TN.index(t) for t in TN}
def frac(y, t, side):
    j = ti[t]; return float((y[j] - yb[j]) / (yi[j] - yb[j])) if side == "in" else float((yi[j] - y[j]) / (yi[j] - yb[j]))
lm = lambda y: float((y[ti["lm_loss_wiki"]] + y[ti["lm_loss_story"]]) / 2)
bgi = [ti[t] for t in TN if t.startswith("bg_")]
R = {"cells": {}, "methods": {}, "hybrids": {}}
for t in PR:
    for side in ("in", "out"):
        bgy = yb if side == "in" else yi
        for k in P["ks"]:
            nulls = [frac(run(f"{t}|{side}|{k}|null{r}"), t, side) for r in range(10)]
            cell = {"null_mean": float(np.mean(nulls)), "null_max": float(np.max(nulls))}
            for m in P["methods"]:
                s = P["sets"][f"{t}|{side}|{k}|{m}"]; y = run(f"{t}|{side}|{k}|{m}")
                cell[m] = dict(obs=round(frac(y, t, side), 3), pred=None if s["pred_frac"] is None else round(s["pred_frac"], 3),
                               beats_all_nulls=bool(frac(y, t, side) > max(nulls)),
                               d_lm=round(lm(y) - lm(bgy), 3), d_knowledge=round(float(y[ti["chat_knowledge"]] - bgy[ti["chat_knowledge"]]), 3),
                               d_bg_mean_abs=round(float(np.abs(y[bgi] - bgy[bgi]).mean()), 3))
            R["cells"][f"{t}|{side}|{k}"] = cell
for m in P["methods"]:
    c = [v[m] for v in R["cells"].values()]
    o = np.array([x["obs"] for x in c]); pr = [x["pred"] for x in c]
    R["methods"][m] = dict(mean_obs=round(float(o.mean()), 3),
        mean_obs_in=round(float(np.mean([v[m]["obs"] for k, v in R["cells"].items() if "|in|" in k])), 3),
        mean_obs_out=round(float(np.mean([v[m]["obs"] for k, v in R["cells"].items() if "|out|" in k])), 3),
        by_k={k: round(float(np.mean([v[m]["obs"] for kk, v in R["cells"].items() if kk.endswith(f"|{k}")])), 3) for k in P["ks"]},
        by_trait={t: round(float(np.mean([v[m]["obs"] for kk, v in R["cells"].items() if kk.startswith(t + "|")])), 3) for t in PR},
        beats_random=int(sum(x["beats_all_nulls"] for x in c)),
        pred_mae=None if pr[0] is None else round(float(np.mean([abs(a - b) for a, b in zip(o, pr)])), 3),
        mean_d_lm=round(float(np.mean([x["d_lm"] for x in c])), 3))
R["methods"]["random"] = dict(mean_obs=round(float(np.mean([v["null_mean"] for v in R["cells"].values()])), 3))
# head to head per cell vs cross
for m in P["methods"]:
    if m == "cross": continue
    w = sum(v[m]["obs"] > v["cross"]["obs"] + 0.05 for v in R["cells"].values()); l = sum(v[m]["obs"] < v["cross"]["obs"] - 0.05 for v in R["cells"].values())
    R["methods"][m]["vs_cross_win_tie_loss"] = [int(w), 24 - int(w) - int(l), int(l)]
# hybrids
G = np.array(P["hybrids"]["G"]); dose = G.mean(1)
bands = {"all": dose >= 0, "near_base": dose < 0.2, "mid": (dose >= 0.2) & (dose <= 0.8), "near_instruct": dose > 0.8}
cc = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-9 and np.std(b) > 1e-9 else None
for t in PR:
    obs = np.array([frac(run(f"hyb{i}"), t, "in") for i in range(len(G))]); preds = {k: np.array(v) for k, v in P["hybrids"]["pred_frac_discovery_units"][t].items()}
    pd = preds["dose_only"]; R["hybrids"][t] = {}
    for bn, mk in bands.items():
        R["hybrids"][t][bn] = {k: dict(mae=round(float(np.abs(p[mk] - obs[mk]).mean()), 3), r_beyond_dose=None if k == "dose_only" else cc(p[mk] - pd[mk], obs[mk] - pd[mk]))
                               for k, p in preds.items()}
        R["hybrids"][t][bn]["n"] = int(mk.sum())
json.dump(R, open(out, "w"), indent=1)
print("METHOD mean_obs (in/out) by_k beats_random pred_MAE dLM vs_cross")
for m, v in R["methods"].items(): print(f"{m:10s}", {k: v[k] for k in v if k != 'by_trait'}); print("           by trait", v.get("by_trait"))
for t in PR:
    for bn in ("near_base", "mid", "near_instruct"):
        h = R["hybrids"][t][bn]; print(f"HYB {t:13s} {bn:13s} n{h['n']:3d} " + " | ".join(f"{k} {x['mae']}/{None if x['r_beyond_dose'] is None else round(x['r_beyond_dose'], 2)}" for k, x in h.items() if k != "n"))
