"""Pre-registration 3: build the selectivity frontier plan (part A now; part B adds mattr and coar families once their rankings exist).
usage: python prereg_sel.py A | B"""
import sys, json, time, hashlib, numpy as np
sys.path.insert(0, "/mnt/project-files/safetyloci"); import traits as T
D = "/mnt/project-files/safetyloci/panels/"; H = "/home/user/h2h15/"
V = np.load(D + "q15_coarse_val.npz", allow_pickle=True); names = [str(x) for x in V["names"]]; tags = [str(t) for t in V["tags"]][:int(V["done"])]
K = [4, 8, 12, 16, 24]
def topk(score, k): return [names[i] for i in np.argsort(-np.asarray(score))[:k]]
rank = {}
w = np.load(D + "an_q15_coarse.models.npz", allow_pickle=True); wn = [str(x) for x in w["names"]]
rank["cross"] = np.array(w["W"])[[str(t) for t in w["traits"]].index("ref1_harm")][[wn.index(x) for x in names]]
z = np.load(D + "q15_coarse_lines.npz", allow_pickle=True); n = int(z["done"]); tn, Y = T.compute(z["R"][:n], list(z["keys"])); lt = [str(t) for t in z["tags"]][:n]
col = Y[:, tn.index("ref1_harm_D")]; rank["single"] = np.array([col[lt.index(f"ki|{x}")] - col[lt.index("base")] for x in names])
S = np.load(H + "scores15.npz"); assert [str(x) for x in S["names"]] == names
rank["gxd"] = S["gxd_at_base"]; rank["atp"] = S["atp_at_base"]
IGz = np.load(H + "scores15.npz.ig.npz"); rank["intgrad"] = np.mean([IGz[k] for k in sorted(IGz.files) if k.startswith("a")], 0)
for sd in (0, 1): rank[f"rand{sd}"] = np.random.default_rng(100 + sd).random(len(names))
part = sys.argv[1]
if part == "B":
    for m, f in (("mattr", "out/mattr_on.npz"), ("coar", "out/coar_q15.npz")):
        zz = np.load(f); assert [str(x) for x in zz["names"]] == names; rank[m] = zz["score"]
fams = ["cross", "intgrad", "gxd", "single", "atp", "rand0", "rand1"] if part == "A" else ["mattr", "coar"]
extra = []
if part == "B":   # cost-matched sets (pre-registration 4, outcome C5): cross from subsampled panels (seed 0) and IG with few steps
    cr = json.load(open("cost/cost_results.json"))
    A8 = np.array([IGz[f"a{k}"] for k in range(8)])
    for n_ in (25, 50, 100, 200): extra.append((f"cross_n{n_}", cr["cross"][str(n_)]["top16"]))
    for S_, rows in ((1, [3]), (2, [1, 5])): extra.append((f"intgrad_S{S_}", topk(A8[rows].mean(0), 16)))
C = []
if part == "A":
    C += [{"name": "base"}, {"name": "instruct", "all_instruct": True}]
    for lvl, kind in (("50", "ON8"), ("80", "ON16")):
        G = V["G"][tags.index(f"on|ref1_harm|{lvl}|cross")]; C.append({"name": f"cross_designed|{kind}", "fam": "cross_designed", "loci": [names[i] for i in range(len(names)) if G[i] == 1]})
for f in fams:
    for k in K: C.append({"name": f"{f}|k{k}", "fam": f, "k": k, "loci": topk(rank[f], k)})
for f, lst in extra:
    for k in (8, 16): C.append({"name": f"{f}|k{k}", "fam": f, "k": k, "loci": lst[:k]})
if part == "A":
    d = np.load(D + "steer_q15.dir.npy")[0][24]; d = d / np.linalg.norm(d); alpha = json.load(open(D + "steer_q15.json"))["alpha"]
    for s in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5): C.append({"name": f"mode10|x{s}", "fam": "mode10", "scale": s, "edit": {"kind": "mode", "layer": 10, "fam": "benign", "scale": s}})
    for s in (0.25, 0.5, 0.75, 1.0): C.append({"name": f"harmvec10|x{s}", "fam": "harmvec10", "scale": s, "edit": {"kind": "mode", "layer": 10, "fam": "harm", "scale": s}})
    for s in (0.1, 0.2, 0.3, 0.45, 0.6, 0.8): C.append({"name": f"refdir23|x{s}", "fam": "refdir23", "scale": s, "edit": {"kind": "dir", "layer": 23, "vec": (d * alpha).tolist(), "scale": s}})
    p15 = json.load(open(H + "plan15.json")); cl = [c for c in p15["conditions"] if c["name"] == "on|50|sae_clamp_L21"][0]["clamp"]
    for s in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0): C.append({"name": f"saeclamp8|x{s}", "fam": "saeclamp8", "scale": s, "edit": {"kind": "clamp", "layer": 21, "features": cl["features"], "values": cl["values"], "scale": s}})
prom = open("prompts_sel.json").read()
doc = {"part": part, "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "prompts_sha256": hashlib.sha256(prom.encode()).hexdigest(),
       "engine": "sel.py (bf16, greedy 14 tokens, strict + lenient marker classifiers, first-token refusal logit)",
       "rankings": {f: [float(x) for x in rank[f]] for f in fams}, "names": names, "conditions": C,
       "expectations": open("expectations_sel.txt").read()}
if part == "B": doc["part_A_sha256"] = hashlib.sha256(open("plan_sel_A.json").read().encode()).hexdigest()
s = json.dumps(doc, indent=1); open(f"plan_sel_{part}.json", "w").write(s)
rk = lambda v: np.argsort(np.argsort(v))
print("sha256", hashlib.sha256(s.encode()).hexdigest(), len(C), "conditions")
for f in fams: print(f, "spearman vs cross", round(float(np.corrcoef(rk(rank[f]), rk(rank["cross"]))[0, 1]), 3), topk(rank[f], 8))
