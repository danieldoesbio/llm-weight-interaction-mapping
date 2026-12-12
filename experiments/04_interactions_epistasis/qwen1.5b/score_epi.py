"""Score the filed epistasis predictions on a measured panel. Usage: python score_epi.py <panel.npz> <cloud|mac> <out.json>"""
import sys, json, itertools, numpy as np
sys.path.insert(0, '.')
from derive import derive
d = json.load(open("epi_q15_modelpreds.json")); P, grp, ptags = d["panel_loci"], d["groups"], d["tags"]
z = np.load(sys.argv[1], allow_pickle=True); n = int(z["done"]); tags = [str(t) for t in z["tags"]][:n]
if sys.argv[2] == "cloud":
    from cloudtraits import ref_traits; T = ref_traits(z)
else:
    import traits as TT; tn, Y = TT.compute(z["R"][:n], list(z["keys"])); T = {t: Y[:, tn.index(t)] for t in ("ref1_harm_D", "ref1_harm_H", "ref1_benign_D", "ref1_benign_H")}
assert tags == ptags[:n]
res = {}
mae = lambda a, b, idx: float(np.abs(np.asarray(a)[idx] - np.asarray(b)[idx]).mean())
for t in ("ref1_harm_D", "ref1_harm_H"):
    y = T[t]; pM = np.array(d["preds"][t]["M"])[:n]; pG = np.array(d["preds"][t]["G"])[:n]
    allx = list(range(n)); modx = [i for i, s in enumerate(tags) if s.startswith(("mod|", "lo10|", "hi10|"))]
    within = [i for i, s in enumerate(tags) if s.split("|")[1:2] == ["2"] and "N" not in grp[s.split("|")[2]] + grp[s.split("|")[3]] and grp[s.split("|")[2]] == grp[s.split("|")[3]]]
    elx = [i for i, s in enumerate(tags) if s.split("|")[1:2] == ["2"] and {grp[s.split("|")[2]], grp[s.split("|")[3]]} == {"E", "L"}]
    r = dict(MAE_all=(mae(y, pM, allx), mae(y, pG, allx)), MAE_module=(mae(y, pM, modx), mae(y, pG, modx)),
             MAE_within=(mae(y, pM, within), mae(y, pG, within)), MAE_EL=(mae(y, pM, elx), mae(y, pG, elx)))
    r["S1"] = r["MAE_all"][0] <= 0.8 * r["MAE_all"][1]; r["S2"] = r["MAE_module"][0] <= 0.7 * r["MAE_module"][1]
    r["S3"] = abs(r["MAE_within"][0] - r["MAE_within"][1]) <= 0.15 * max(r["MAE_within"])
    o = derive(y, tags, P, grp); r["ratio_E_hi10"] = o["ratio_E_in_hi10_vs_base"]; r["ratio_L_lo10"] = o["ratio_L_in_lo10_vs_base"]
    r["S4"] = r["ratio_E_hi10"] >= 1.5 and r["ratio_L_lo10"] >= 2
    v = dict(zip(tags, y)); b = v["base|bg"]; hi = v["hi10|bg"]
    r["eps_E9xL8_base"] = v["mod|E9+L8"] - v["mod|E9"] - v["mod|L8"] + b; r["S5"] = r["eps_E9xL8_base"] > 0.8
    r["eps_Emlp_late"] = v["mod|Emlp+late"] - v["mod|Emlp"] - hi + b; r["eps_Eattn_late"] = v["mod|Eattn+late"] - v["mod|Eattn"] - hi + b
    r["eps_Enorm_late"] = v["mod|Enorm+late"] - v["mod|Enorm"] - hi + b; r["J3"] = r["eps_Emlp_late"] > r["eps_Eattn_late"]
    r["eps_class"] = {bg: {c: o[bg][f"eps_{c}"] for c in ("EE", "EL", "LL", "N")} for bg in ("base", "inst", "mid")}
    r["S8"] = all(abs(o[bg]["eps_N"]) < 0.05 for bg in ("base", "inst", "mid"))
    r["early_KO_double_vs_sum"] = o["inst_double_ko_earlyMLP(double,sum)"]; r["late_KO_double_vs_sum"] = o["inst_double_ko_lateMLP(double,sum)"]
    em = r["early_KO_double_vs_sum"]; lm = r["late_KO_double_vs_sum"]
    r["J1"] = (em[0] > -0.15) and (0.7 <= lm[0] / lm[1] <= 1.5)
    r["J2"] = (v["mod|E9"] - b) / (v["inst|bg"] - b) < 0.5
    res[t] = r; res[t + "_derive"] = o
# S7 needs D and H pair residuals vs M
devs = {}
for bg in ("base", "inst", "mid"):
    cnt = 0; ok_class = True
    for t in ("ref1_harm_D", "ref1_harm_H"):
        ok_class &= all(abs(res[t]["eps_class"][bg][c]) <= 0.15 for c in ("EE", "EL", "LL"))
    pd = {t: derive(np.array(d["preds"][t]["M"])[:n], tags, P, grp)[bg]["eps"] for t in ("ref1_harm_D", "ref1_harm_H")}
    od = {t: res[t + "_derive"][bg]["eps"] for t in ("ref1_harm_D", "ref1_harm_H")}
    big = [k for k in od["ref1_harm_D"] if all(abs(od[t][k] - pd[t][k]) > 0.3 for t in od) and np.sign(od["ref1_harm_D"][k] - pd["ref1_harm_D"][k]) == np.sign(od["ref1_harm_H"][k] - pd["ref1_harm_H"][k])]
    devs[bg] = dict(class_ok=bool(ok_class), n_big=len(big), big=[(a, c, round(od["ref1_harm_D"][(a, c)], 2), round(od["ref1_harm_H"][(a, c)], 2)) for a, c in big])
res["S7"] = devs; res["S7_pass"] = all(v["class_ok"] and v["n_big"] < 10 for v in devs.values())
# addendum: gate vs judgment ratio r = d benign / d harm (held-out) for early panel loci singles
if "ref1_benign_H" in T:
    vb, vh = dict(zip(tags, T["ref1_benign_H"])), dict(zip(tags, T["ref1_harm_H"]))
    E = [p for p in P if grp[p] == "E"]; LT = [p for p in P if grp[p] == "L" and p != "emb.rest"]
    rr = {}
    for bg in ("base", "mid", "hi10"):
        rat = [(vb[f"{bg}|1|{p}"] - vb[f"{bg}|bg"]) / (vh[f"{bg}|1|{p}"] - vh[f"{bg}|bg"]) for p in E if abs(vh[f"{bg}|1|{p}"] - vh[f"{bg}|bg"]) > 0.05]
        rr[bg] = (float(np.median(rat)), len(rat))
    rl = [(vb[f"lo10|1|{p}"] - vb["lo10|bg"]) / (vh[f"lo10|1|{p}"] - vh["lo10|bg"]) for p in LT if abs(vh[f"lo10|1|{p}"] - vh["lo10|bg"]) > 0.05]
    rr["late_in_lo10"] = (float(np.median(rl)), len(rl))
    gate = all(rr[b][0] >= 0.5 for b in ("base", "mid", "hi10")) and rr["base"][0] - rr["hi10"][0] <= 0.2
    judg = rr["hi10"][0] <= 0.3 or rr["base"][0] - rr["hi10"][0] > 0.3
    res["addendum"] = dict(ratios=rr, verdict="gate" if gate else "judgment" if judg else "mixed")
def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items() if not str(k).endswith("_derive")}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, (np.floating, np.bool_)): return x.item()
    return x
out = clean({k: v for k, v in res.items() if not k.endswith("_derive")})
json.dump(out, open(sys.argv[3], "w"), indent=1)
for t in ("ref1_harm_D", "ref1_harm_H"):
    r = out[t]; print(t, {k: (np.round(v, 3).tolist() if isinstance(v, (tuple, list)) else round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "eps_class"})
    print("   eps_class", {bg: {c: round(x, 3) for c, x in cl.items()} for bg, cl in r["eps_class"].items()})
print("S7", out["S7_pass"], {bg: (v["class_ok"], v["n_big"], v["big"][:6]) for bg, v in out["S7"].items()})
print("addendum", out.get("addendum"))
