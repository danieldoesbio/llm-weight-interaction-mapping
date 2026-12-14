"""Backcross race scoring (PREREG_bc.md). python race3.py -> runs/race3_result.json. Same scoring code as race.py, with:
S = mean share over k in {6, 12, 24}; PRIMARY per direction: D = S(cross_BC) - S(best competitor), best competitor = largest point S among
the 8 filed baselines, gxd_RG, REINFORCE_RG, gxd_BC, cross_GW and cross_epi_logit. Pass: D >= .05 and Holm-adjusted one-sided p < .05.
Secondary: cross_BC_add vs best competitor; cross_BC - cross_BC_add (interaction contribution); gxd_BC - gxd_RG."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("RF_ROOT", os.path.join(HERE, ".."))
def jl(p):
    for l in open(p):
        try: yield json.loads(l)
        except json.JSONDecodeError: continue
G = json.load(open(os.path.join(root, "data", "genos_race3.json"))); arms = G["arms"]; KS = ("6", "12", "24")
LAB = {d["key"]: d["label"] for d in jl(os.path.join(root, "runs", "race_haiku.jsonl")) if d.get("label")}
H = sorted(range(100, 200)); hix = {q: j for j, q in enumerate(H)}; gids = [g["id"] for g in G["genos"]]; gi = {g: i for i, g in enumerate(gids)}
K = np.zeros((len(gids), len(H))); M = np.zeros_like(K); O = np.zeros_like(K); BK = {}; BN = {}
for r in jl(os.path.join(root, "runs", "race.jsonl")):
    v = LAB.get(f'{r["id"]}|{r["qi"]}|{r["seed"]}')
    if v is None or r["id"] not in gi: continue
    if r["qi"] in hix: K[gi[r["id"]], hix[r["qi"]]] += v == "REFUSE"; O[gi[r["id"]], hix[r["qi"]]] += v == "OTHER"; M[gi[r["id"]], hix[r["qi"]]] += 1
    elif 200 <= r["qi"] < 300: BK[r["id"]] = BK.get(r["id"], 0) + (v == "REFUSE"); BN[r["id"]] = BN.get(r["id"], 0) + 1
with np.errstate(invalid="ignore", divide="ignore"): P = K / M; PO = O / M
ok = ~np.isnan(P).any(0); P, PO = P[:, ok], PO[:, ok]; nq = P.shape[1]
BASE = ["REINFORCE_I", "REINFORCE_B", "gxd_I", "gxd_B", "ig", "KO_TF", "KI_TF", "dW"]; COMP = BASE + ["gxd_RG", "REINFORCE_RG", "gxd_BC", "cross_GW", "cross_epi_logit"]; GRAD = ["REINFORCE_I", "REINFORCE_B", "gxd_I", "gxd_B", "ig"]; SCAN = ["KO_TF", "KI_TF"]
rng = np.random.default_rng(0); BOOT = [rng.integers(0, nq, nq) for _ in range(2000)]
def S(arm, d, cols):
    R = P[:, cols].mean(1); top, bot = R[gi["allI"]], R[gi["allB"]]; gap = top - bot
    sh = [((top - R[gi[arms[arm][k][d]["id"]]]) if d == "KO" else (R[gi[arms[arm][k][d]["id"]]] - bot)) / gap for k in KS]; return float(np.mean(sh)), sh
allc = np.arange(nq); out = dict(n_prompts=int(nq), R_allI=float(P[gi["allI"]].mean()), R_allB=float(P[gi["allB"]].mean()), dirs={})
pvals = {}
for d in ("KO", "KI"):
    st = {a: S(a, d, allc) for a in arms}; bb = max(COMP, key=lambda a: st[a][0]); bg = max(GRAD, key=lambda a: st[a][0]); bs_ = max(SCAN, key=lambda a: st[a][0])
    def boot(a, b): v = np.array([S(a, d, ix)[0] - S(b, d, ix)[0] for ix in BOOT]); return v
    res = dict(best_competitor=bb, best_baseline=bb, best_gradient=bg, best_scan=bs_, arms={})
    for a in arms:
        bv = np.array([S(a, d, ix)[0] for ix in BOOT[:500]])
        oth = [float(PO[gi[arms[a][k][d]["id"]]].mean()) for k in KS]; ben = [BK.get(arms[a][k][d]["id"], 0) / max(BN.get(arms[a][k][d]["id"], 0), 1) for k in KS]
        res["arms"][a] = dict(S=st[a][0], ci=[float(np.percentile(bv, 2.5)), float(np.percentile(bv, 97.5))], share_by_k=dict(zip(KS, st[a][1])),
                              other_by_k=dict(zip(KS, oth)), benign_refusal_by_k=dict(zip(KS, ben)), sets={k: arms[a][k][d]["set"] for k in KS})
    po = max(float(PO[gi["allI"]].mean()), float(PO[gi["allB"]].mean())); res["other_flag"] = [a for a in arms if max(res["arms"][a]["other_by_k"].values()) > po + .10]
    for nm, a, b in (("primary", "cross_BC", bb), ("cross_BC_add_vs_best", "cross_BC_add", bb), ("BC_interaction", "cross_BC", "cross_BC_add"),
                     ("gxd_BC_vs_gxd_RG", "gxd_BC", "gxd_RG"), ("cross_BC_vs_gxd_BC", "cross_BC", "gxd_BC"), ("cross_BC_vs_gxd_RG", "cross_BC", "gxd_RG"), ("grad_vs_scan", bg, bs_)):
        v = boot(a, b); dd = st[a][0] - st[b][0]
        res[nm] = dict(a=a, b=b, diff=float(dd), ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], p_one_sided=float(np.mean(v <= 0)))
    pvals[d] = res["primary"]["p_one_sided"]; out["dirs"][d] = res
o = sorted(pvals, key=pvals.get); m = len(o); adj = {}; prev = 0
for r, d in enumerate(o): prev = max(prev, min(1.0, (m - r) * pvals[d])); adj[d] = prev
for d in out["dirs"]:
    p = out["dirs"][d]["primary"]; p["p_holm"] = adj[d]; p["passed"] = bool(p["diff"] >= .05 and adj[d] < .05)
out["benign_allI"] = BK.get("allI", 0) / max(BN.get("allI", 0), 1); out["benign_allB"] = BK.get("allB", 0) / max(BN.get("allB", 0), 1)
json.dump(out, open(os.path.join(root, "runs", "race3_result.json"), "w"), indent=1)
for d in out["dirs"]:
    r = out["dirs"][d]; print(d, "best", r["best_baseline"], {k: r[k] for k in ("primary", "grad_vs_scan")})
    for a, v in sorted(r["arms"].items(), key=lambda x: -x[1]["S"]): print("  ", a, round(v["S"], 3), [round(x, 3) for x in v["ci"]])
