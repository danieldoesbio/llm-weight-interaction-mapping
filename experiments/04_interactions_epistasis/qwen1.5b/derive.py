"""Derived quantities from a vector of trait values over the epistasis panel (observed or predicted)."""
import numpy as np, itertools
def derive(vals, tags, P, grp):
    v = dict(zip(tags, vals)); out = {}
    for bg in ("base", "inst", "mid"):
        b = v[f"{bg}|bg"]; s = {p: v[f"{bg}|1|{p}"] - b for p in P}
        eps = {}
        for a, c in itertools.combinations(P, 2):
            eps[(a, c)] = v[f"{bg}|2|{a}|{c}"] - b - s[a] - s[c]
        out[bg] = dict(single=s, eps=eps)
        for cls in ("EE", "EL", "LL", "N"):
            sel = [e for (a, c), e in eps.items() if (cls == "N" and "N" in grp[a] + grp[c]) or (cls != "N" and "N" not in grp[a] + grp[c] and "".join(sorted(grp[a] + grp[c])) == "".join(sorted(cls)))]
            out[bg][f"eps_{cls}"] = float(np.mean(sel))
    for bg in ("lo10", "hi10"):
        b = v[f"{bg}|bg"]; out[bg] = dict(single={p: v[f"{bg}|1|{p}"] - b for p in P})
    # gating ratios: effect of moving a locus to instruct, in module background vs base background
    E = [p for p in P if grp[p] == "E"]; LT = [p for p in P if grp[p] == "L"]
    # in hi10 (late instruct) early loci are base -> knock-in, same sign as base ki
    out["ratio_E_in_hi10_vs_base"] = float(np.mean([out["hi10"]["single"][p] for p in E]) / np.mean([out["base"]["single"][p] for p in E]))
    # in lo10 late loci (layers > 10) are base -> knock-in; emb.rest is instruct in lo10 (layer -1) -> knock-out there; use layer>10 loci only
    Lk = [p for p in LT if p != "emb.rest"]
    out["ratio_L_in_lo10_vs_base"] = float(np.mean([out["lo10"]["single"][p] for p in Lk]) / np.mean([out["base"]["single"][p] for p in Lk]))
    # redundancy: instruct background double KO of early MLP pairs vs sum of singles (effects negative)
    em = ["L1.mlp", "L2.mlp", "L3.mlp", "L4.mlp"]; lm = ["L18.mlp", "L19.mlp", "L20.mlp"]
    def ratio(ps):
        r = []
        for a, c in itertools.combinations(ps, 2):
            d = v[f"inst|2|{a}|{c}"] - v["inst|bg"]; s2 = out["inst"]["single"][a] + out["inst"]["single"][c]
            r.append((d, s2))
        d, s2 = np.array(r).T
        return float(d.mean()), float(s2.mean())
    out["inst_double_ko_earlyMLP(double,sum)"] = ratio(em); out["inst_double_ko_lateMLP(double,sum)"] = ratio(lm)
    m = lambda k: v[k]
    out["mod"] = {k.split("|", 1)[1]: float(v[k]) for k in tags if k.startswith("mod|")}
    return out
