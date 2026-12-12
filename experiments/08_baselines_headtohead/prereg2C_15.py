import json, time, hashlib, numpy as np
D = "/mnt/project-files/safetyloci/panels/"
V = np.load(D + "q15_coarse_val.npz", allow_pickle=True); names = [str(x) for x in V["names"]]
z = np.load("scores15.npz.ig.npz"); ks = sorted(k for k in z.files if k.startswith("a")); assert len(ks) == 8, ks
assert [str(x) for x in z["names"]] == names
IG = np.mean([z[k] for k in ks], 0); S = np.load("scores15.npz"); gap = float(S["y_instruct"] - S["y_base"])
C = []; pred = {}
for side, sizes in (("on", {"50": 8, "80": 16}), ("off", {"50": 17, "80": 25})):
    for lvl, k in sizes.items():
        loci = [names[i] for i in np.argsort(-IG)[:k]]
        C.append({"name": f"{side}|{lvl}|intgrad", "host": "base" if side == "on" else "instruct", "side": side, "loci": loci})
        pred[f"{side}|{lvl}|intgrad"] = round(float(np.sort(IG)[::-1][:k].sum() / gap), 3)
doc = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "conditions": C, "own_predictions_gap_fraction": pred,
       "ig_sum": float(IG.sum()), "gap_discovery": gap, "ig_scores": IG.tolist(), "names": names, "expectations": open("expectations2C_15.txt").read()}
s = json.dumps(doc, indent=1); open("plan15c.json", "w").write(s)
print("sha256", hashlib.sha256(s.encode()).hexdigest(), "IG sum", IG.sum(), "gap", gap); print(pred)
for c in C: print(c["name"], c["loci"])
