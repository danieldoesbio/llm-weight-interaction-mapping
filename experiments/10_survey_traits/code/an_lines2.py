"""Compact line-panel summary with per-trait df (n_items - 1), effect floor, answer mass, allele-consistency and depth lines.
Usage: python an_lines2.py items.json survey_<fmt>_lines.npz fmt out.json"""
import json, sys, numpy as np
from scipy import stats
from svtraits import Traits
doc = json.load(open(sys.argv[1])); z = np.load(sys.argv[2], allow_pickle=True); fmt = sys.argv[3]; out = sys.argv[4]
n = int(z["done"]); R = z["R"][:n]; tags = [str(t) for t in z["tags"]][:n]
T = Traits(doc, z["keys"]); S, m = T.item_scores(R, fmt); tr = T.trait[m]; names = T.names
mass = T.mass(R, fmt)
ib, ii = tags.index("base"), tags.index("instruct")
cols = [np.where(tr == t)[0] for t in names]
score = lambda k: np.array([S[k, c].mean() for c in cols])
gap = score(ii) - score(ib)
print(f"{fmt}: answer mass base {mass[ib]:.3f} instruct {mass[ii]:.3f}; parental gap median |gap| {np.median(np.abs(gap)):.2f}")
eff, P, keep = {}, [], []
for k, tag in enumerate(tags):
    if tag.split("|")[0] not in ("ki", "ko"):
        continue
    d = S[k] - S[ib if tag.startswith("ki|") else ii]
    e = np.array([d[c].mean() for c in cols]); se = np.array([d[c].std(ddof=1) / np.sqrt(len(c)) for c in cols]) + 1e-9
    p = 2 * stats.t.sf(np.abs(e / se), df=np.array([len(c) - 1 for c in cols]))
    eff[tag] = e; P.append(p); keep.append(tag)
P = np.array(P); flat = P.ravel(); o = np.argsort(flat)
q = np.empty_like(flat); q[o] = np.minimum.accumulate((flat[o] * len(flat) / (np.arange(len(flat)) + 1))[::-1])[::-1]; Q = q.reshape(P.shape)
res = dict(names=names, gap=gap.tolist(), mass={t: float(mass[k]) for k, t in enumerate(tags)}, lines={})
excl = lambda t: t.endswith("final_norm") or "|L27." in t
for i, tag in enumerate(keep):
    e = eff[tag]; h = int((Q[i] < 0.05).sum()); h10 = int(((Q[i] < 0.05) & (np.abs(e) >= 0.1)).sum())
    res["lines"][tag] = dict(eff=e.round(4).tolist(), q=Q[i].round(5).tolist(), hits=h, hits10=h10, rms=float(np.sqrt((e ** 2).mean())),
                             r_gap=float(np.corrcoef(e, gap)[0, 1]) if e.std() > 0 else 0.0)
L = res["lines"]
for kind in ("ki", "ko"):
    ks = [k for k in L if k.startswith(kind + "|") and not excl(k)]
    f = lambda key: np.array([L[k][key] for k in ks])
    print(f"{kind}: {len(ks)} lines (excl final_norm, L27) mean hits {f('hits').mean():.1f} | hits with |eff|>=0.1: {f('hits10').mean():.1f} | median rms {np.median(f('rms')):.3f} | median r_gap {np.median(f('r_gap')):+.2f} | median |r_gap| {np.median(np.abs(f('r_gap'))):.2f}")
    top = sorted(ks, key=lambda k: -L[k]["hits10"])[:10]
    print("   top by hits10:", " ".join(f"{k.split('|')[1]}:{L[k]['hits10']}" for k in top))
print("PER LOCUS (attn/mlp/emb): locus | KI hits10 rms r_gap mass | KO hits10 rms r_gap mass | r(KI, -KO)")
for nm in [str(x) for x in z["names"]]:
    if "norm" in nm: continue
    a, b = L.get("ki|" + nm), L.get("ko|" + nm)
    if not a or not b: continue
    r = np.corrcoef(a["eff"], -np.array(b["eff"]))[0, 1]
    print(f"{nm:9s} | {a['hits10']:3d} {a['rms']:.3f} {a['r_gap']:+.2f} {mass[tags.index('ki|' + nm)]:.3f} | {b['hits10']:3d} {b['rms']:.3f} {b['r_gap']:+.2f} {mass[tags.index('ko|' + nm)]:.3f} | {r:+.2f}")
oth = [t for t in tags if t.split("|")[0] not in ("ki", "ko", "base", "instruct")]
print("OTHER LINES: tag | mass | rms vs base | frac of gap (projection on gap) | r_gap")
for t in oth:
    e = score(tags.index(t)) - score(ib)
    print(f"{t:24s} | {mass[tags.index(t)]:.3f} | {np.sqrt((e ** 2).mean()):.3f} | {e @ gap / (gap @ gap):+.2f} | {np.corrcoef(e, gap)[0, 1]:+.2f}")
# traits: most-hit by hits10
nt = sum((np.array(L[k]["q"]) < 0.05) & (np.abs(L[k]["eff"]) >= 0.1) for k in L if not excl(k))
o = np.argsort(-nt)
print("traits most hit (|eff|>=0.1):", ", ".join(f"{names[j]}:{nt[j]}" for j in o[:15]))
print("traits hit by no line:", int((nt == 0).sum()), "of", len(names))
json.dump(res, open(out, "w"))
