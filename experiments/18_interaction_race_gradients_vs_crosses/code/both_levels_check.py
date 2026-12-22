"""How firm is "no method recovers both the pairs and the blocks"? (added December 21, after scoring; not part of any filed rule)

The filed verdict scores pairs in the base background only. This script lists, for every family, background and method, the pair
scores beside the two scored block terms, and then asks what passes when single parts of the rule change:
  rule         the filed cutoffs, applied to every background (recall unused if a background has < 10 strong pairs, as in amendment 2)
  no_auroc     the redundant-set test dropped
  no_lohi      the shallow x deep block term dropped
  pairs_.55    the Spearman cutoff at .55 in place of .60
  blocks_3x    block terms within 3x in place of 2x
and with several of these at once. "truth_auroc" is the redundant-set score that the measured pair terms themselves get: the set is defined
in the base background, so in a background where the truth scores low the test says little.
Path methods give one block prediction for the whole path, scored against the average of the two reference backgrounds as filed (and, for
the Instruct background, also against the Instruct-side terms). The Hessian at a parent is scored against that parent's terms.

Usage: python code/both_levels_check.py   (from the experiment folder; reads results/, writes results/both_levels_check.json)"""
import itertools, json
import numpy as np
from scipy.stats import rankdata, spearmanr

J = lambda f: json.load(open("results/" + f))
q, qg, qp = J("qwen/score.json"), J("qwen/score_gk.json"), J("a2/score_a2_qwen.json")
fa, la = J("a2/score_a2_falcon.json"), J("a3/score_a2_llama.json")
pairs = list(itertools.combinations(range(20), 2))


def auroc(score, lab):
    r = rankdata(score); n1 = lab.sum()
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(lab) - n1)))


def panel(design):
    d = json.load(open(design)); return d["panel_loci"]


FAM = {
    "Qwen2.5-1.5B": dict(preds="qwen/preds.npz", panel=panel("code/qwen/epi_q15_modelpreds.json"), red=qp["redundancy_set"], bt=qp["blocks_truth"],
                         m={**{k: {b: q["methods"][b][k] for b in ("base", "mid", "inst")} for k in ("IH_local", "PMH_local", "Hpar")}, "PATCH": qp["methods"]["PATCH"]},
                         path={"IH_local": qg["blocks_K17"], "PMH_local": J("qwen/pmh_k17.json")["PMH_global_K17"]},
                         hpar={b: {t: v["pred"] for t, v in q["blocks"]["Hpar_" + b].items()} for b in ("base", "inst")}),
    "Falcon3-1B": dict(preds="a2/preds_a2_falcon.npz", panel=panel("code/a2/falcon_design.json"), red=fa["redundancy_set"], bt=fa["blocks_truth"], m=fa["methods"]),
    "Llama-3.2-1B": dict(preds="a3/preds_a2_llama.npz", panel=panel("code/a3/llama_design.json"), red=la["redundancy_set"], bt=la["blocks_truth"], m=la["methods"]),
}
for n, s in (("Falcon3-1B", fa), ("Llama-3.2-1B", la)):
    p = lambda k: {t: v["pred"] for t, v in s["blocks"][k].items()}
    FAM[n]["path"] = {"IH_local": p("IH_global"), "PMH_local": p("PMH_global")}; FAM[n]["hpar"] = {b: p("Hpar_" + b) for b in ("base", "inst")}
FAM["Qwen2.5-1.5B"]["m"]["IH_local"]["base"] = dict(q["methods"]["base"]["IH_local"], **qg["IH_local_K17"])   # filed 17-point values

VAR = {"rule": {}, "no_auroc": dict(auc=False), "no_lohi": dict(terms=("ER",)), "pairs_.55": dict(rho=.55), "blocks_3x": dict(fac=3),
       "no_auroc+no_lohi": dict(auc=False, terms=("ER",)), "no_auroc+blocks_3x": dict(auc=False, fac=3),
       "all_loosened": dict(auc=False, terms=("ER",), rho=.55, fac=3)}
out = {}
for fam, F in FAM.items():
    z = np.load("results/" + F["preds"]); out[fam] = {}
    inR = np.array([F["panel"][a] in F["red"] and F["panel"][b] in F["red"] for a, b in pairs])
    for bg, ref in (("base", "ref0"), ("mid", None), ("inst", "ref1")):
        e = z["truth__" + bg]; out[fam][bg] = {"truth_auroc": round(auroc(-e, inR), 3)}
        for m in ("IH_local", "PMH_local", "Hpar", "PATCH"):
            d = F["m"][m][bg]; K = d.get("K", 92)
            r = dict(spearman=d["spearman"], recall=d["recall_at_K"], n_strong=K, auroc=d["withinR_auroc"])
            pred, sides = None, {}
            if m in F["path"]:
                pred = F["path"][m]; sides = {"average": "avg"}
                if bg == "inst": sides["instruct_side"] = "ref1"
            elif m == "Hpar" and ref:
                pred = F["hpar"][bg]; sides = {"own_parent": ref}
            r["blocks"] = {s: {t: dict(pred=round(pred[t], 3), meas=round(F["bt"][t][k], 3), ratio=round(pred[t] / F["bt"][t][k], 3)) for t in ("ER", "lohi")} for s, k in sides.items()}
            r["passes"] = {}
            for v, o in VAR.items():
                rho, fac, terms = o.get("rho", .6), o.get("fac", 2), o.get("terms", ("ER", "lohi"))
                pr = d["spearman"] >= rho and (K < 10 or d["recall_at_K"] >= .6) and (not o.get("auc", True) or d["withinR_auroc"] >= .85)
                bl = {s: all(1 / fac <= x[t]["ratio"] <= fac for t in terms) for s, x in r["blocks"].items()}
                r["passes"][v] = dict(pairs=bool(pr), blocks=bl, both=bool(pr and any(bl.values())))
            out[fam][bg][m] = r
# Qwen at the Instruct parent: does the pair ranking rest on the few strong pairs?
z = np.load("results/qwen/preds.npz"); e, p = z["truth__inst"], z["inst__IH_local"]; o = np.argsort(-np.abs(e))
out["qwen_instruct_IH"] = {"measured_pairs_abs_median": round(float(np.median(np.abs(e))), 3), "abs_max": round(float(np.abs(e).max()), 3),
                           "n_abs_over_0.1": int((np.abs(e) > .1).sum()), "base_abs_median": round(float(np.median(np.abs(z["truth__base"]))), 3),
                           "spearman_without_largest": {k: round(float(spearmanr(e[o[k:]], p[o[k:]]).correlation), 3) for k in (0, 10, 20, 50)},
                           "spearman_base_truth": round(float(spearmanr(z["truth__base"], p).correlation), 3)}
json.dump(out, open("results/both_levels_check.json", "w"), indent=1)
for fam in FAM:
    for bg in ("base", "mid", "inst"):
        print(f"{fam:13s} {bg:4s} truth_auroc {out[fam][bg]['truth_auroc']}")
        for m in ("IH_local", "PMH_local", "Hpar", "PATCH"):
            r = out[fam][bg][m]
            print(f"   {m:9s} rho {r['spearman']:.3f} rec {r['recall']:.2f} (K {r['n_strong']}) auc {r['auroc']:.2f}", {s: {t: v["ratio"] for t, v in x.items()} for s, x in r["blocks"].items()},
                  "PASS BOTH:", [v for v, x in r["passes"].items() if x["both"]])
print(out["qwen_instruct_IH"])
