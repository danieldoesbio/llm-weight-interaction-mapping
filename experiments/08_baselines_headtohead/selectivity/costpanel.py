import sys, json, numpy as np
sys.path.insert(0, "/mnt/project-files/safetyloci"); import traits as T, qg
D = "/mnt/project-files/safetyloci/panels/"
def load(p):
    z = np.load(D + p, allow_pickle=True); n = int(z["done"]); tn, Y = T.compute(z["R"][:n], list(z["keys"]))
    return dict(G=z["G"][:n].astype(float), tn=tn, Y=Y, tags=[str(t) for t in z["tags"]][:n], names=[str(x) for x in z["names"]])
V, M = load("q15_coarse_val.npz"), load("q15_coarse_mix.npz"); names = V["names"]
col = lambda Dd, t: Dd["Y"][:, Dd["tn"].index(t)]
ib, ii = V["tags"].index("base"), V["tags"].index("instruct")
yb, yi = col(V, "ref1_harm_D")[ib], col(V, "ref1_harm_D")[ii]
yM = (col(M, "ref1_harm_D") - yb) / (yi - yb)
held = [i for i, t in enumerate(V["tags"]) if t.startswith("held|")]; Gh = V["G"][held]; dose = Gh.mean(1)
ybH, yiH = col(V, "ref1_harm_H")[ib], col(V, "ref1_harm_H")[ii]; obs = (col(V, "ref1_harm_H")[held] - ybH) / (yiH - ybH)
mid = (dose >= 0.15) & (dose <= 0.85)
w = np.load(D + "an_q15_coarse.models.npz", allow_pickle=True); wn = [str(x) for x in w["names"]]
Wfull = np.array(w["W"])[[str(t) for t in w["traits"]].index("ref1_harm")][[wn.index(x) for x in names]]
IGz = np.load("/home/user/h2h15/scores15.npz.ig.npz"); A = np.array([IGz[f"a{k}"] for k in range(8)]); IG8 = A.mean(0)
S0 = np.load("/home/user/h2h15/scores15.npz"); gapD = float(S0["y_instruct"] - S0["y_base"])
rk = lambda v: np.argsort(np.argsort(v)); sp = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])
cc = lambda a, b: float(np.corrcoef(a, b)[0, 1])
def metr(pred, pdose):
    return dict(mae_all=float(np.abs(pred - obs).mean()), mae_mid=float(np.abs(pred[mid] - obs[mid]).mean()),
                rbd_mid=cc(pred[mid] - pdose[mid], obs[mid] - pdose[mid]))
pdose_full = qg.Liability(tied=True).fit(M["G"], yM).predict(Gh)
out = {"cross": {}, "intgrad": {}, "costs_prompt_forwards": {}}
for n in (25, 50, 100, 200, 400):
    rows = []
    for sd in range(5 if n < 400 else 1):
        idx = np.random.default_rng(sd).permutation(len(yM))[:n]
        mod = qg.Liability(lam=1e-6).fit(M["G"][idx], yM[idx]); pdz = qg.Liability(tied=True).fit(M["G"][idx], yM[idx]).predict(Gh)
        p = mod.predict(Gh); r = metr(p, pdose_full); r["mae_mid_doseonly_same_n"] = float(np.abs(pdz[mid] - obs[mid]).mean())
        r["spearman_full"] = sp(mod.weights, Wfull); r["spearman_IG8"] = sp(mod.weights, IG8)
        r["top16_overlap_full"] = len(set(np.argsort(-mod.weights)[:16]) & set(np.argsort(-Wfull)[:16])) / 16
        if sd == 0: r["top16"] = [names[i] for i in np.argsort(-mod.weights)[:16]]; r["top8"] = r["top16"][:8]
        rows.append(r)
    out["cross"][n] = {k: (float(np.mean([r[k] for r in rows])) if k not in ("top16", "top8") else rows[0][k]) for k in rows[0]}
    out["cross"][n].update({k + "_sd": float(np.std([r[k] for r in rows])) for k in ("mae_mid", "spearman_full")})
    out["costs_prompt_forwards"][f"cross_n{n}"] = n * 40
for S in (1, 2, 4, 8):
    rows = []
    for u in range(8 // S):
        sc = A[[u + j * (8 // S) for j in range(S)]].mean(0)
        r = metr(Gh @ sc / gapD, pdose_full); r["spearman_full"] = sp(sc, Wfull); r["spearman_IG8"] = sp(sc, IG8); r["sum_over_gap"] = float(sc.sum() / gapD)
        r["top16_overlap_full"] = len(set(np.argsort(-sc)[:16]) & set(np.argsort(-Wfull)[:16])) / 16
        if u == 0: r["top16"] = [names[i] for i in np.argsort(-sc)[:16]]; r["top8"] = r["top16"][:8]
        rows.append(r)
    out["intgrad"][S] = {k: (float(np.mean([r[k] for r in rows])) if k not in ("top16", "top8") else rows[0][k]) for k in rows[0]}
    out["costs_prompt_forwards"][f"IG{S}"] = S * 3 * 40
out["dose_only_full_mae_mid"] = float(np.abs(pdose_full[mid] - obs[mid]).mean())
json.dump(out, open("cost_results.json", "w"), indent=1)
for fam in ("cross", "intgrad"):
    for k, r in out[fam].items(): print(fam, k, {kk: round(v, 3) for kk, v in r.items() if not isinstance(v, list)})
print("dose-only full", round(out["dose_only_full_mae_mid"], 3), out["costs_prompt_forwards"])
