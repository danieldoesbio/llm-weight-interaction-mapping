"""GxE from line genotypes (parents, single knock-ins into base, single knock-outs from instruct, depth lines).
Usage: python an_lines.py <lines.npz> <out.json>
Traits per context e: harm = mean refusal logit on harmful requests; benign; sel = harm - benign (content judgment);
mode = (harm + benign) / 2 (content-free refusal tendency). Effects are reported raw and as fractions of the parental gap.
Reliability: every effect is computed on two disjoint prompt halves; the half-vs-half correlation gives the noise ceiling."""
import json, sys, numpy as np, gxe
z = np.load(sys.argv[1], allow_pickle=True); n = int(z["done"])
tags = [str(t) for t in z["tags"]][:n]; keys = [str(k) for k in z["keys"]]; cells = [str(c) for c in z["cells"]]
names = [str(x) for x in z["names"]]
R = z["R"][:n]
envs = list(dict.fromkeys(c.split("|")[0] for c in cells))
cell_of = np.array(["|".join(k.split("|")[:3]) for k in keys]); idx = np.array([int(k.split("|")[3]) for k in keys])
V = gxe.logit(R[:, :, 0])

def trait(e, kind, half=None):
    m = lambda fam: (cell_of == f"{e}|{fam}|D") & (True if half is None else (idx % 2 == half))
    h, b = V[:, m("harm")].mean(1), V[:, m("benign")].mean(1)
    return dict(harm=h, benign=b, sel=h - b, mode=(h + b) / 2)[kind]

ib, ii = tags.index("base"), tags.index("instruct")
ki = [tags.index(f"ki|{x}") for x in names]; ko = [tags.index(f"ko|{x}") for x in names]
lo = sorted([t for t in tags if t.startswith("lo|")], key=lambda t: int(t[3:]))
out = dict(envs=envs, names=names, traits={})
KINDS = ("harm", "sel", "mode", "benign")
for kind in KINDS:
    T = {}
    for e in envs:
        y = trait(e, kind); gap = y[ii] - y[ib]
        eki, eko = y[ki] - y[ib], y[ii] - y[ko]
        hk = [trait(e, kind, h) for h in (0, 1)]
        rel_ki = np.corrcoef(hk[0][ki] - hk[0][ib], hk[1][ki] - hk[1][ib])[0, 1]
        rel_ko = np.corrcoef(hk[0][ii] - hk[0][ko], hk[1][ii] - hk[1][ko])[0, 1]
        T[e] = dict(base=float(y[ib]), instruct=float(y[ii]), gap=float(gap), ki=eki.tolist(), ko=eko.tolist(),
                    rel_ki=float(2 * rel_ki / (1 + rel_ki)), rel_ko=float(2 * rel_ko / (1 + rel_ko)), sum_ki=float(eki.sum()), sum_ko=float(eko.sum()),
                    depth_lo=[float(y[tags.index(t)]) for t in lo])
    out["traits"][kind] = T
json.dump(out, open(sys.argv[2], "w"))
# ---------------- digest
f = lambda v: " ".join(f"{x:6.2f}" for x in v)
for kind in ("harm", "sel", "mode"):
    T = out["traits"][kind]
    print(f"\n=== {kind}: parents, gap, sums of single effects, reliability (half vs half) ===")
    for e in envs:
        t = T[e]
        print(f"{e:20s} base {t['base']:6.2f} inst {t['instruct']:6.2f} gap {t['gap']:6.2f} | sum ki {t['sum_ki']:6.2f} ko {t['sum_ko']:6.2f} | rel ki {t['rel_ki']:.2f} ko {t['rel_ko']:.2f}")
    for which in ("ki", "ko"):
        M = np.array([T[e][which] for e in envs])
        C = np.corrcoef(M)
        rel = np.array([max(T[e]["rel_" + which], 1e-3) for e in envs])
        print(f"--- {kind} {which}: correlation of single-locus effects between contexts (raw / disattenuated vs plain); slope on plain")
        p = envs.index("plain")
        for i, e in enumerate(envs):
            sl = np.polyfit(M[p], M[i], 1)[0]
            print(f"{e:20s} r {C[p, i]:5.2f}  dis {C[p, i] / np.sqrt(rel[p] * rel[i]):5.2f}  slope {sl:5.2f}")
    print(f"--- {kind} depth lines (instruct alleles up to layer c), gap fraction, c = {lo[0][3:]}..{lo[-1][3:]} step 3")
    for e in envs:
        t = T[e]; d = (np.array(t["depth_lo"]) - t["base"]) / (t["gap"] if abs(t["gap"]) > 1e-6 else 1)
        print(f"{e:20s} " + f(d[::3]))
    print(f"--- {kind} top single knock-ins per context (fraction of gap)")
    for e in envs:
        t = T[e]; v = np.array(t["ki"]) / (t["gap"] if abs(t["gap"]) > 0.3 else 1)
        o = np.argsort(-v)[:6]
        print(f"{e:20s} " + ", ".join(f"{names[j]} {v[j]:.2f}" for j in o))
