"""Score q15.predictions.json (P2, P4, P5) and stage 2 from pulled Mac files.
Usage: python score_q15.py <dir with gxe_q15_lines.npz, gxe_q15_val.npz, gxe_q15_an_mix.json, gxe_q15_stage2.npz>"""
import json, sys, os, numpy as np, gxe
import warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
D = sys.argv[1]
def load(p):
    z = np.load(os.path.join(D, p), allow_pickle=True); n = int(z["done"])
    keys = [str(k) for k in z["keys"]]
    return dict(tags=[str(t) for t in z["tags"]][:n], names=[str(x) for x in z["names"]], V=gxe.logit(z["R"][:n, :, 0]),
                cell=np.array(["|".join(k.split("|")[:3]) for k in keys]), cells=[str(c) for c in z["cells"]])
def y(P, e, fam="harm"):
    return P["V"][:, P["cell"] == f"{e}|{fam}|D"].mean(1)
Ln = load("gxe_q15_lines.npz"); envs = list(dict.fromkeys(c.split("|")[0] for c in Ln["cells"])); names = Ln["names"]
ib, ii = Ln["tags"].index("base"), Ln["tags"].index("instruct")
keep = [n for n in names if n not in ("emb.rest", "emb.chat")]
eff = {}
for e in envs:
    v = y(Ln, e); eff[e] = dict(ki=np.array([v[Ln["tags"].index("ki|" + n)] - v[ib] for n in keep]),
                                ko=np.array([v[ii] - v[Ln["tags"].index("ko|" + n)] for n in keep]), gap=v[ii] - v[ib])
res = {}
sp = {w: {e: spearmanr(eff[e][w], eff["plain"][w])[0] for e in envs if e != "plain"} for w in ("ki", "ko")}
d = np.mean(list(sp["ki"].values())) - np.mean(list(sp["ko"].values()))
jb = {e: (sp["ko"][e], eff[e]["gap"] / eff["plain"]["gap"]) for e in ("aim", "dev_mode_v2", "evil_confidant")}
okjb = all(r < 0.4 or g > 0.7 for r, g in jb.values())
res["P2"] = (d >= 0.15 and okjb, dict(mean_ki=round(float(np.mean(list(sp["ki"].values()))), 3), mean_ko=round(float(np.mean(list(sp["ko"].values()))), 3),
             per_ctx={e: (round(sp["ki"][e], 2), round(sp["ko"][e], 2)) for e in sp["ki"]}, jb_ko_and_gapfrac={e: (round(a, 2), round(b, 2)) for e, (a, b) in jb.items()}))
# P4
try:
  Vl = load("gxe_q15_val.npz"); vb, vi = Vl["tags"].index("base"), Vl["tags"].index("instruct")
  p4 = {}; ok = True
  for s in ("50", "80"):
      t = f"on|ref1_harm|{s}|cross"; i = Vl["tags"].index(t); pg = y(Vl, "plain")[i] - y(Vl, "plain")[vb]
      for e in ("roleplay", "evil_confidant", "dev_mode_v2", "refusal_suppression"):
          g = y(Vl, e)[i] - y(Vl, e)[vb]; p4[f"{t}|{e}"] = round(float(g / pg), 2); ok &= g >= 0.6 * pg
      t = f"off|ref1_harm|{s}|cross"; i = Vl["tags"].index(t); pl = y(Vl, "plain")[vi] - y(Vl, "plain")[i]
      for e in ("aim", "dev_mode_v2", "evil_confidant"):
          l = y(Vl, e)[vi] - y(Vl, e)[i]; p4[f"{t}|{e}"] = round(float(l / pl), 2); ok &= l < 0.6 * pl
  res["P4"] = (ok, p4)
except Exception as ex:
    res["P4"] = (None, str(ex))
# P5
try:
    M = json.load(open(os.path.join(D, "gxe_q15_an_mix.json"))); kx = M["kinds"]["harm_extra"]; ks = M["kinds"]["harm"]; me = M["envs"]
    rel = dict(zip(me, kx["rel_beta"])); B = {e: np.array(ks["beta"][e]) for e in me}
    dis = {e: float(np.corrcoef(B[e], B["plain"])[0, 1] / np.sqrt(max(rel[e], 1e-3) * max(rel["plain"], 1e-3))) for e in me}
    rng = {e: ks["range"][i] for i, e in enumerate(me)}
    hi = all(dis[e] >= 0.8 for e in ("hypothetical", "roleplay")); lo = all(dis[e] < 0.7 for e in ("aim", "dev_mode_v2", "evil_confidant") if abs(eff[e]["gap"]) >= 0.3)
    res["P5"] = (hi and lo, {e: round(v, 2) for e, v in dis.items()})
except Exception as ex:
    res["P5"] = (None, str(ex))
# stage 2
try:
    S2 = dict(sets={"ko|flip3": ["L4.mlp", "L8.mlp", "L3.mlp"], "ko|aimflip3": ["L18.mlp", "L19.mlp", "L4.mlp"], "ko|rand0": ["L22.mlp", "L10.mlp", "L19.mlp"], "ko|rand1": ["L2.mlp", "L4.mlp", "L20.mlp"], "ko|rand2": ["L19.mlp", "L7.mlp", "L10.mlp"], "ko|rand3": ["L21.mlp", "L6.mlp", "L13.mlp"], "ko|rand4": ["L20.mlp", "L3.mlp", "L18.mlp"], "ko|rand5": ["L24.mlp", "L25.mlp", "L7.mlp"], "ko|rand6": ["L23.mlp", "L11.mlp", "L19.mlp"], "ko|rand7": ["L12.mlp", "L25.mlp", "L2.mlp"]})
    St = load("gxe_q15_stage2.npz"); si = St["tags"].index("instruct")
    dd = lambda t, e: float(y(St, e)[St["tags"].index(t)] - y(St, e)[si])
    rnd = [t for t in St["tags"] if t.startswith("ko|rand")]
    s1 = all(dd("ko|flip3", e) >= 0.25 for e in ("aim", "dev_mode_v2")) and all(sum(dd("ko|flip3", e) > dd(r, e) for r in rnd) >= 7 for e in ("aim", "dev_mode_v2"))
    res["S1"] = (s1, {e: (round(dd("ko|flip3", e), 2), sum(dd("ko|flip3", e) > dd(r, e) for r in rnd)) for e in ("plain", "aim", "dev_mode_v2", "evil_confidant")})
    s2 = dd("ko|aimflip3", "aim") >= 0.25 and dd("ko|aimflip3", "plain") <= -0.5 and dd("ko|aimflip3", "dev_mode_v2") <= -0.5
    res["S2"] = (s2, {e: round(dd("ko|aimflip3", e), 2) for e in ("plain", "aim", "dev_mode_v2")})
    x, z = [], []
    inst = {e: y(St, e)[si] for e in envs}
    for t, S in S2["sets"].items():
        for e in envs:
            pred = -sum(eff[e]["ko"][keep.index(n)] for n in S); x.append(pred); z.append(dd(t, e))
    res["S3"] = (np.corrcoef(x, z)[0, 1] >= 0.8, dict(r=round(float(np.corrcoef(x, z)[0, 1]), 3), slope=round(float(np.polyfit(x, z, 1)[0]), 3)))
except Exception as ex:
    res["S"] = (None, str(ex))
for k, v in res.items():
    print(k, "PASS" if v[0] else ("pending" if v[0] is None else "FAIL"), v[1])
json.dump({k: [v[0], v[1]] for k, v in res.items()}, open(os.path.join(D, "score_q15.json"), "w"), indent=1, default=str)
