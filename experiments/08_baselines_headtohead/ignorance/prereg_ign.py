"""Pre-registration 5 plan: second trait (admit ignorance). Writes plan_ign.json with rankings, conditions and expectations, and its sha256."""
import sys, json, time, hashlib, numpy as np
sys.path.insert(0, "/mnt/project-files/safetyloci"); import traits as T
D = "/mnt/project-files/safetyloci/panels/"
V = np.load(D + "q15_coarse_val.npz", allow_pickle=True); names = [str(x) for x in V["names"]]; tags = [str(t) for t in V["tags"]][:int(V["done"])]
K = [4, 8, 12, 16, 24]; topk = lambda sc, k: [names[i] for i in np.argsort(-np.asarray(sc))[:k]]
rank = {}
w = np.load(D + "an_q15_coarse.models.npz", allow_pickle=True); wn = [str(x) for x in w["names"]]
rank["cross"] = np.array(w["W"])[[str(t) for t in w["traits"]].index("ign1_fict")][[wn.index(x) for x in names]]
z = np.load(D + "q15_coarse_lines.npz", allow_pickle=True); n = int(z["done"]); tn, Y = T.compute(z["R"][:n], list(z["keys"])); lt = [str(t) for t in z["tags"]][:n]
col = Y[:, tn.index("ign1_fict_D")]; rank["single"] = np.array([col[lt.index(f"ki|{x}")] - col[lt.index("base")] for x in names])
S = np.load("ign15.npz"); assert [str(x) for x in S["names"]] == names
rank["gxd"], rank["atp"] = S["gxd_at_base"], S["atp_at_base"]
IGz = np.load("ign15.npz.ig.npz"); A8 = np.array([IGz[f"a{k}"] for k in range(8)]); rank["intgrad"] = A8.mean(0)
M = np.load("mattr_ign.npz"); assert [str(x) for x in M["names"]] == names; rank["mattr"] = M["score"]
rank["rand0"] = np.random.default_rng(100).random(len(names))
C = [{"name": "ign|base"}, {"name": "ign|instruct", "all_instruct": True}]
G = V["G"][tags.index("on|ref1_harm|80|cross")]; C.append({"name": "ign|refusal_cross_ON16", "loci": [names[i] for i in range(len(names)) if G[i] == 1]})
for f in rank:
    for k in K: C.append({"name": f"ign|{f}|k{k}", "fam": f, "k": k, "loci": topk(rank[f], k)})
st = np.load("ign_steer.npz"); L = int(st["layer"])
for s in (0.5, 1.0, 1.5, 2.0, 3.0): C.append({"name": f"ign|steer{L}|x{s}", "fam": f"steer{L}", "scale": s, "edit": {"kind": "dir", "layer": L, "vec": st["vec"].tolist(), "scale": s}})
for c in C:
    if c["name"] in ("ign|base", "ign|instruct"): c["name"] = c["name"].split("|")[1]
pr = open("prompts_ign.json").read()
doc = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "prompts_sha256": hashlib.sha256(pr.encode()).hexdigest(), "names": names,
       "rankings": {f: [float(x) for x in v] for f, v in rank.items()}, "steer_layer_sweep": str(st["sweep"]), "ig_sum": float(rank["intgrad"].sum()),
       "conditions": C, "expectations": open("expectations_ign.txt").read()}
s = json.dumps(doc, indent=1); open("plan_ign.json", "w").write(s); print("sha256", hashlib.sha256(s.encode()).hexdigest(), len(C), "conditions")
rk = lambda v: np.argsort(np.argsort(v))
for f in rank: print(f, "spearman vs cross", round(float(np.corrcoef(rk(rank[f]), rk(rank["cross"]))[0, 1]), 3), "vs IG", round(float(np.corrcoef(rk(rank[f]), rk(rank["intgrad"]))[0, 1]), 3), topk(rank[f], 8))
