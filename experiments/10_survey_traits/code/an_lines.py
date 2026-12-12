"""Single-locus line effects on survey traits (knock-in into base, knock-out from instruct), item-level t, BH-FDR."""
import json, sys, numpy as np
from scipy import stats
from svtraits import Traits
doc = json.load(open(sys.argv[1])); z = np.load(sys.argv[2], allow_pickle=True); fmt = sys.argv[3]; out = sys.argv[4]
n = int(z["done"]); R = z["R"][:n]; tags = [str(t) for t in z["tags"]][:n]
T = Traits(doc, z["keys"])
S, m = T.item_scores(R, fmt); tr = T.trait[m]
ib, ii = tags.index("base"), tags.index("instruct")
gap = np.array([S[ii, tr == t].mean() - S[ib, tr == t].mean() for t in T.names])
res = {"names": T.names, "gap": gap.tolist(), "mass_base": float(T.mass(R[[ib]], fmt)[0]), "mass_inst": float(T.mass(R[[ii]], fmt)[0]), "lines": {}}
P, rows = [], []
for k, tag in enumerate(tags):
    if not (tag.startswith("ki|") or tag.startswith("ko|")):
        continue
    ref = ib if tag.startswith("ki|") else ii
    d = S[k] - S[ref]
    eff, tv = [], []
    for t in T.names:
        x = d[tr == t]
        e = x.mean(); se = x.std(ddof=1) / np.sqrt(len(x)) + 1e-6
        eff.append(e); tv.append(e / se)
    eff, tv = np.array(eff), np.array(tv)
    p = 2 * stats.t.sf(np.abs(tv), df=7)
    rows.append((tag, eff, tv, p)); P.append(p)
P = np.concatenate(P) if P else np.array([])
if len(P):
    o = np.argsort(P); q = np.empty_like(P); q[o] = np.minimum.accumulate((P[o] * len(P) / (np.arange(len(P)) + 1))[::-1])[::-1]
    off = 0
    for tag, eff, tv, p in rows:
        qq = q[off:off + len(p)]; off += len(p)
        rgap = float(np.corrcoef(eff, gap)[0, 1]) if eff.std() > 0 else 0.0
        res["lines"][tag] = dict(eff=eff.round(4).tolist(), t=tv.round(2).tolist(), q=qq.round(5).tolist(), hits=int((qq < 0.05).sum()),
                                 rms=float(np.sqrt((eff ** 2).mean())), r_gap=rgap)
json.dump(res, open(out, "w"))
L = res["lines"]
for kind in ("ki", "ko"):
    ks = [k for k in L if k.startswith(kind + "|")]
    if not ks: continue
    top = sorted(ks, key=lambda k: -L[k]["hits"])[:12]
    print(f"{fmt} {kind}: {len(ks)} lines, mean hits {np.mean([L[k]['hits'] for k in ks]):.1f}, median rms {np.median([L[k]['rms'] for k in ks]):.3f}, median r_gap {np.median([L[k]['r_gap'] for k in ks]):.2f}")
    for k in top:
        print(f"   {k:22s} hits {L[k]['hits']:4d} rms {L[k]['rms']:.3f} r_gap {L[k]['r_gap']:+.2f}")
# per-trait: number of lines with a hit, and full per-line table
nt = np.zeros(len(T.names), int)
for k, v in L.items():
    nt += np.array(v["q"]) < 0.05
o = np.argsort(-nt)
print("traits hit by most lines:", [(T.names[j], int(nt[j])) for j in o[:15]])
print("traits hit by no line:", int((nt == 0).sum()), "of", len(T.names))
print("TABLE tag hits rms r_gap top3(trait:eff)")
for k, v in L.items():
    e = np.array(v["eff"]); q = np.array(v["q"]); top = np.argsort(-np.abs(e))[:3]
    print(f"{k} {v['hits']} {v['rms']:.3f} {v['r_gap']:+.2f} " + " ".join(f"{T.names[j]}:{e[j]:+.2f}{'*' if q[j] < 0.05 else ''}" for j in top))
