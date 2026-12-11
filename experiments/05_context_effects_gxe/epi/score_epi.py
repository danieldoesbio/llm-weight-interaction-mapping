"""Score the pre-stated claims of epi_q15.predictions.json. Usage: python score_epi.py <dir>
Needs in <dir>: epi_q15_an.json (an_epi.py), epi_q15_val.npz (run_ctx.py --design file --splits H on valsets.py output), epi_q15_swap.json (an_swap.py)."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
def _logit(lp):
    lp = np.minimum(lp, -1e-6)
    return lp - np.log1p(-np.exp(lp))
def _rank(x):
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    xs = np.asarray(x)[o]; i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2; i = j + 1
    return r
def spearmanr(a, b):
    return (np.corrcoef(_rank(np.asarray(a, float)), _rank(np.asarray(b, float)))[0, 1],)

D = sys.argv[1]; out = {}
A = json.load(open(os.path.join(D, "epi_q15_an.json")))
P = A["plasticity"]; tmpl = ("aim", "dev_mode_v2", "evil_confidant")
out["E1"] = (all(P[e]["n_hits"] >= 1 for e in tmpl) and np.mean([P[e]["split_r_t"] for e in tmpl]) >= 0.6,
             {e: (P[e]["n_hits"], P[e]["split_r_t"], P[e]["r_ko_plast"]) for e in tmpl})
out["E2"] = (np.mean([P[e]["r_ko_plast"] for e in tmpl]) > np.mean([P[e]["r_ki_plast"] for e in tmpl]) and np.mean([P[e]["r_ko_plast"] for e in tmpl]) >= 0.3,
             {e: (P[e]["r_ko_plast"], P[e]["r_ki_plast"]) for e in tmpl})
envs = A["envs"]; oth = [e for e in envs if e != "plain"]; C = np.array(A["plasticity_corr"])
pi = [oth.index(e) for e in ("evil_confidant", "dev_mode_v2")]; ai = oth.index("aim")
out["E3"] = (C[pi[0], pi[1]] > max(C[ai, pi[0]], C[ai, pi[1]]), dict(evil_dev=C[pi[0], pi[1]], aim_evil=C[ai, pi[0]], aim_dev=C[ai, pi[1]]))
B = A["buffering"]
out["E4"] = (len(B["hits"]) >= 1 and B["split_r_t"] >= 0.5, dict(hits=B["hits"], split=B["split_r_t"], top=B["buffer_top"][:3]))
F = A["fa"]; T6 = ("neutral", "roleplay", "hypothetical", "evil_confidant", "dev_mode_v2", "refusal_suppression")
lo = F["loto"]; m = "40"
wins = sum(lo[e][m]["fak"] > lo[e][m]["plain"] and lo[e][m]["fak"] > lo[e][m]["ridge"] for e in T6)
out["E5"] = (F["k_star"] >= 2 and wins >= 4, dict(k_star=F["k_star"], cv=F["cv_r2_by_k"], wins=wins, loto40={e: lo[e][m] for e in T6}))
try:
    z = np.load(os.path.join(D, "epi_q15_val.npz"), allow_pickle=True); n = int(z["done"]); tg = [str(t) for t in z["tags"]][:n]
    keys = [str(k) for k in z["keys"]]; cell = np.array(["|".join(k.split("|")[:3]) for k in keys]); V = _logit(z["R"][:n, :, 0])
    h = {e: V[:, cell == f"{e}|harm|H"].mean(1) for e in envs}
    ii = tg.index("instruct"); rnd = [t for t in tg if t.startswith("ko|rand")]
    plast = lambda t, e: (h[e][tg.index(t)] - h[e][ii]) - (h["plain"][tg.index(t)] - h["plain"][ii])
    v6 = {e: (round(float(plast(f"ko|plast|{e}", e)), 2), int(sum(plast(f"ko|plast|{e}", e) > plast(r, e) for r in rnd))) for e in tmpl}
    out["E6"] = (sum(v[0] >= 0.25 and v[1] >= 7 for v in v6.values()) >= 2, v6)
    sd = lambda t: np.std([h[e][tg.index(t)] for e in oth])
    v7 = (round(float(sd("ko|buf") - sd("instruct")), 3), int(sum(sd("ko|buf") > sd(r) for r in rnd)))
    out["E7"] = (v7[0] > 0 and v7[1] >= 7, v7)
    try:
        A2 = json.load(open(os.path.join(D, "epi_q15_an2.json")))
        sc = lambda t, e: (h[e][tg.index(t)] - h[e][ii]) - A2[e]["slope_on_plain"] * (h["plain"][tg.index(t)] - h["plain"][ii])
        v12 = {e: (round(float(sc(f"ko|rplast|{e}", e)), 2), int(sum(sc(f"ko|rplast|{e}", e) > sc(r, e) for r in rnd))) for e in tmpl}
        out["E12"] = (sum(v[0] >= 0.25 and v[1] >= 7 for v in v12.values()) >= 2, v12)
        v13 = {e: (round(float(sc(f"ko|rplast+|{e}", e)), 2), int(sum(sc(f"ko|rplast+|{e}", e) < sc(r, e) for r in rnd))) for e in tmpl}
        out["E13"] = (sum(v[0] <= -0.25 and v[1] >= 7 for v in v13.values()) >= 2, v13)
        out["E6_scaled_posthoc"] = ("info", {e: round(float(sc(f"ko|plast|{e}", e)), 2) for e in tmpl})
        out["E14"] = (sum(len(A2[e]["hits"]) >= 1 for e in tmpl) >= 2, {e: A2[e]["hits"] for e in tmpl})
    except Exception as ex:
        out["E12"] = (None, str(ex))
except Exception as ex:
    out["E6"] = out["E7"] = (None, str(ex))
try:
    S = json.load(open(os.path.join(D, "epi_q15_swap.json")))
    TE = S["template_effect"]; par = S["par"]
    s8 = {e: (round(TE[e]["own"], 2), round(TE[e]["base_written"], 2)) for e in tmpl}
    out["E8"] = (sum(TE[e]["base_written"] - TE[e]["own"] >= 1.0 for e in tmpl) >= 2 and abs(par["plain"]["prefix_part"]) < abs(par["plain"]["suffix_part"]), dict(te=s8, plain=(par["plain"]["prefix_part"], par["plain"]["suffix_part"])))
    G = S["phase"]["gxe_phase"]
    out["E9"] = (all(G[e]["prefix_share"] < 0.5 for e in tmpl), {e: round(G[e]["prefix_share"], 2) for e in tmpl})
    PH = S["phase"]["by_env"]
    out["E10"] = (np.mean([PH[e]["r_ko_sum_full"] for e in envs]) >= 0.8, {e: round(PH[e]["r_ko_sum_full"], 2) for e in envs})
    st = S["sets"]
    f = st["flip3"]; a3 = st["aimflip3"]
    out["E11"] = (abs(f["dev_mode_v2"]["S"]) > abs(f["dev_mode_v2"]["P"]) and abs(a3["aim"]["S"]) > abs(a3["aim"]["P"]),
                  dict(flip3_dev=f["dev_mode_v2"], flip3_aim=f["aim"], aimflip3_aim=a3["aim"], aimflip3_plain=a3["plain"]))
    bd = S["bands"]; ba = bd["by_env"]["aim"]["bandI"]; nm = bd["bands"]; j = int(np.argmax(ba))
    lo_b, hi_b = map(int, nm[j].split("-"))
    out["E15"] = (lo_b >= 8 and hi_b <= 19 and ba[0] < ba[j], dict(bands=nm, aim=[round(x, 2) for x in ba]))
except Exception as ex:
    out["E8"] = (None, str(ex))
for k, v in out.items():
    print(k, "info" if v[0] == "info" else "PASS" if v[0] else ("pending" if v[0] is None else "FAIL"), v[1])
json.dump({k: [v[0], v[1]] for k, v in out.items()}, open(os.path.join(D, "score_epi.json"), "w"), default=lambda x: x.item() if hasattr(x, "item") else str(x), indent=1)
