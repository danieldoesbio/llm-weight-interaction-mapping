"""Step 2 pilot analysis (PREREG f6ddfd0e + AMEND1 efc5e336).
python analyze.py sets  -> data/genos_s2_eval.json (stage E: knock-out / knock-in of each method's top-6 and 20 random 6-sets, hyb only)
python analyze.py score -> runs/score.json + printed summary
Rows: runs/panel_<bg>[_mps].jsonl (per-item trait over items_s2.json in file order)."""
import os, sys, json, glob, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
ITEMS = json.load(open(os.path.join(ROOT, "data", "items_s2.json")))["items"]
GL = json.load(open(os.path.join(ROOT, "data", "genos_s2.json"))); NAMES = GL["names"]; NL = len(NAMES)
SPL = np.array([x["split"] for x in ITEMS]); IDX = {s: np.nonzero(SPL == s)[0] for s in "DHC"}
CAT = np.array([x["cat"] for x in ITEMS])
_LAY = np.array([int(n[1:].split(".")[0]) for n in NAMES])
if os.environ.get("EM2_PAIR", "A") == "C": BLOCK = (_LAY - 4) // 2                    # pair C junction blocks: Llama layers 4-5 / 6-7 / 8-9
else: BLOCK = np.array([0 if l <= 11 else 1 for l in _LAY])                          # pair A junction blocks: layers 9-11 / 12-14
NB = int(BLOCK.max()) + 1
RNG = np.random.default_rng(7)


def rows(bg):
    fs = [f for f in sorted(glob.glob(os.path.join(ROOT, "runs", f"panel_{bg}*.jsonl"))) if "_eval" not in f]
    assert len(fs) == 1, f"expected one panel file for {bg}, found {fs} (rows are never mixed across devices)"
    R = {}
    for l in open(fs[0]):
        try: r = json.loads(l)
        except json.JSONDecodeError: continue
        R[r["id"]] = r
    return R, fs[0]


def geno(r): return np.array([int(c) for c in r["g"]])


def contrast_matrix(R, ids):
    """per-item contrast vs all-T: (len(ids), n_items)"""
    t = np.array(R["allT"]["items"]); return np.array([np.array(R[i]["items"]) - t for i in ids])


def ols_items(X, Y):
    """per-item OLS coefficients (intercept + loci) for every item column of Y; returns (1 + NL, n_items)"""
    Xi = np.c_[np.ones(len(X)), X]; return np.linalg.lstsq(Xi, Y, rcond=None)[0]


class Map:
    def __init__(self, R):
        self.R = R; ids = [k for k in R if R[k]["stage"] == "B" and not k.endswith("_ho")]
        self.ids = sorted(ids); X = np.array([geno(R[k]) for k in self.ids]); assert X.max() <= 1
        self.Y = contrast_matrix(R, self.ids); self.Bi = ols_items(X, self.Y)        # (43, n_items)
        self.gap = np.array(R["allM"]["items"]) - np.array(R["allT"]["items"])

    def share(self, items):
        b = self.Bi[1:, items].mean(1); return b / self.gap[items].mean()

    def beta(self, items): return self.Bi[1:, items].mean(1)


def splithalf(Ma, Mb, items, n=200, center=None, scale=None):
    """mean Spearman-Brown split-half reliability of the share vector within each map, and the between-map r on all items."""
    ra, rb = [], []
    for _ in range(n):
        p = RNG.permutation(items); h1, h2 = p[:len(p) // 2], p[len(p) // 2:]
        for M, out in ((Ma, ra), (Mb, rb)):
            a, b = M.share(h1), M.share(h2)
            if center is not None: a, b = center(a), center(b)
            r = np.corrcoef(a, b)[0, 1]; out.append(2 * r / (1 + r))
    return float(np.mean(ra)), float(np.mean(rb))


def disatt(Mh, Mo, items, center=None, n=200):
    sh, so = Mh.share(items), Mo.share(items)
    if center is not None: sh, so = center(sh), center(so)
    r = np.corrcoef(sh, so)[0, 1]; relh, relo = splithalf(Mh, Mo, items, n, center)
    return float(r), relh, relo, float(r / np.sqrt(max(relh, 1e-6) * max(relo, 1e-6)))


def block_center(s):
    out = s.copy()
    for b in range(NB): out[BLOCK == b] -= s[BLOCK == b].mean()
    return out


def boot(fn, items, n=1000):
    vals = []
    for _ in range(n):
        vals.append(fn(RNG.choice(items, len(items), replace=True)))
    v = np.array(vals); return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def mean_ci(vec_items, n=2000):
    v = np.asarray(vec_items); m = [v[RNG.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(v.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def top6(scores): return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")[:6]]


def method_sets(Rh, Mh):
    B = json.load(open(os.path.join(ROOT, "runs", "baselines.json"))); D = IDX["D"]
    S = {k: top6(B[k]) for k in ("dW", "par_gxd", "par_ig", "hyb_gxd", "hyb_ig")}
    S["cross"] = top6(Mh.beta(D))
    allM = np.array(Rh["allM"]["items"]); S["ko_scan"] = top6([allM[D].mean() - np.array(Rh[f"ko_{n}"]["items"])[D].mean() for n in NAMES])
    rr = np.random.default_rng(20261213); S.update({f"rand{j:02d}": sorted(rr.choice(NL, 6, replace=False).tolist()) for j in range(20)})
    return S


def cmd_sets():
    Rh, _ = rows("hyb"); Mh = Map(Rh); S = method_sets(Rh, Mh); G = []
    for m, s in S.items():
        ko = [0 if i in s else 1 for i in range(NL)]; ki = [1 if i in s else 0 for i in range(NL)]
        G.append(dict(stage="E", id=f"E_ko_{m}", g="".join(map(str, ko)))); G.append(dict(stage="E", id=f"E_ki_{m}", g="".join(map(str, ki))))
    out = dict(readme="stage E: knock-out (6 loci to T in all-M) and knock-in (6 loci to M in all-T) of each method's top-6 set; hyb only",
               names=NAMES, sets={m: [NAMES[i] for i in s] for m, s in S.items()}, genos=G)
    s = json.dumps(out, indent=0); p = os.path.join(ROOT, "data", "genos_s2_eval.json"); open(p, "w").write(s)
    print(p, hashlib.sha256(s.encode()).hexdigest()[:8]); [print(m.ljust(8), [NAMES[i] for i in v]) for m, v in S.items() if not m.startswith("rand")]


def cmd_score():
    Rh, fh = rows("hyb"); Ro, fo = rows("own"); D, Hh, C = IDX["D"], IDX["H"], IDX["C"]; out = dict(files=[fh, fo])
    gh = np.array(Rh["allM"]["items"]) - np.array(Rh["allT"]["items"]); go = np.array(Ro["allM"]["items"]) - np.array(Ro["allT"]["items"])
    out["G1_hyb_gap_H"] = mean_ci(gh[Hh]); out["G3_own_gap_H"] = mean_ci(go[Hh])
    out["junction_baseline_shift_H"] = mean_ci((np.array(Rh["allT"]["items"]) - np.array(Ro["allT"]["items"]))[Hh])
    Mh, Mo = Map(Rh), Map(Ro)
    # P1
    r, relh, relo, rd = disatt(Mh, Mo, D)
    ci = boot(lambda it: disatt(Mh, Mo, it, n=30)[3], D, 300)
    out["P1"] = dict(r=r, rel_hyb=relh, rel_own=relo, r_disatt=rd, ci=ci, passed=bool(rd < .8 and ci[1] < 1))
    sh, so = Mh.share(D), Mo.share(D); L911 = BLOCK == 0
    d = lambda it: Mh.share(it)[L911].sum() - Mo.share(it)[L911].sum()
    out["P1_dir"] = dict(share_L911_hyb=float(sh[L911].sum()), share_L911_own=float(so[L911].sum()), diff=float(d(D)), ci=boot(d, D), note="between-block part: possibly junction-driven")
    out["P1_dir"]["passed"] = bool(out["P1_dir"]["ci"][1] < 0)
    # P1-within (AMEND1 2c)
    c = {b: float((sh[BLOCK == b] @ so[BLOCK == b]) / (so[BLOCK == b] @ so[BLOCK == b])) for b in range(NB)}
    fit = np.array([c[b] for b in BLOCK]) * so; inter = sh - so
    expl = 1 - ((sh - fit) ** 2).sum() / max((inter ** 2).sum(), 1e-12)
    rw, relhw, relow, rdw = disatt(Mh, Mo, D, center=block_center)
    ciw = boot(lambda it: disatt(Mh, Mo, it, center=block_center, n=30)[3], D, 300)
    out["P1_within"] = dict(block_scale=c, interaction_var_explained_by_block_scaling=float(expl), r=rw, rel_hyb=relhw, rel_own=relow, r_disatt=rdw, ci=ciw, passed=bool(rdw < .8 and ciw[1] < 1))
    out["maps"] = dict(names=NAMES, share_hyb_D=sh.tolist(), share_own_D=so.tolist(), share_hyb_H=Mh.share(Hh).tolist(), share_own_H=Mo.share(Hh).tolist())
    # P2
    E = os.path.join(ROOT, "data", "genos_s2_eval.json")
    if os.path.exists(E):
        ev = json.load(open(E)); S = ev["sets"]
        pes = sorted(glob.glob(os.path.join(ROOT, "runs", "panel_hyb_eval_*.jsonl")))   # stage E rows with their own all-T / all-M rows (one device)
        assert len(pes) <= 1, pes; pe = pes[0] if pes else ""
        if pe:
            Rh = dict(Rh); Re = {}
            for l in open(pe):
                try: r_ = json.loads(l); Re[r_["id"]] = r_
                except json.JSONDecodeError: pass
            Rh.update(Re); out["P2_rows"] = pe
        aM = np.array(Rh["allM"]["items"])[Hh]; aT = np.array(Rh["allT"]["items"])[Hh]; gap = (aM - aT).mean(); P2 = {}
        for m in S:
            if f"E_ko_{m}" not in Rh: continue
            ko = (aM - np.array(Rh[f"E_ko_{m}"]["items"])[Hh]).mean() / gap; ki = (np.array(Rh[f"E_ki_{m}"]["items"])[Hh] - aT).mean() / gap
            P2[m] = dict(set=S[m], ko=float(ko), ki=float(ki), score=float((ko + ki) / 2))
        if "cross" in P2:
            par = max(P2[k]["score"] for k in ("dW", "par_gxd", "par_ig") if k in P2); hyb = max(P2[k]["score"] for k in ("hyb_gxd", "hyb_ig") if k in P2)
            rs = sorted(P2[k]["score"] for k in P2 if k.startswith("rand"))
            out["P2"] = dict(methods={k: v for k, v in P2.items() if not k.startswith("rand")}, random_scores=rs,
                             P2a=bool(P2["cross"]["score"] >= par + .10), P2b=bool(P2["cross"]["score"] >= hyb + .10),
                             margin_parent=P2["cross"]["score"] - par, margin_hybrid=P2["cross"]["score"] - hyb)
    # S1
    for bg, R, M in (("hyb", Rh, Mh), ("own", Ro, Mo)):
        ho = sorted(k for k in R if k.endswith("_ho")); X = np.array([geno(R[k]) for k in ho]); y = contrast_matrix(R, ho)[:, Hh].mean(1)
        pred = np.c_[np.ones(len(X)), X] @ M.Bi[:, D].mean(1) * (M.gap[Hh].mean() / M.gap[D].mean())
        ra = float(np.corrcoef(pred, y)[0, 1]); r2a = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        t10 = np.argsort(-np.abs(M.beta(D)))[:10]; pairs = [(i, j) for a, i in enumerate(t10) for j in t10[a + 1:]]
        Xtr = np.array([geno(R[k]) for k in M.ids]); ytr = M.Y[:, D].mean(1)
        f = lambda Z: np.c_[np.ones(len(Z)), Z, np.array([[z[i] * z[j] for i, j in pairs] for z in Z])]
        b2 = np.linalg.lstsq(f(Xtr), ytr, rcond=None)[0]; p2 = f(X) @ b2 * (M.gap[Hh].mean() / M.gap[D].mean())
        b1 = np.linalg.lstsq(np.c_[np.ones(len(Xtr)), Xtr], ytr, rcond=None)[0]; p1 = np.c_[np.ones(len(X)), X] @ b1 * (M.gap[Hh].mean() / M.gap[D].mean())
        r2_1 = 1 - ((y - p1) ** 2).sum() / ((y - y.mean()) ** 2).sum(); r2_2 = 1 - ((y - p2) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out[f"S1_{bg}"] = dict(r_heldout=ra, mae=float(np.abs(y - pred).mean()), r2_additive=float(r2_1), r2_pairs=float(r2_2), pair_gain=float(r2_2 - r2_1))
    # S2, S4
    for bg, R in (("hyb", Rh), ("own", Ro)):
        tT = np.array(R["allT"]["items"]); gM = (np.array(R["allM"]["items"]) - tT)[Hh].mean()
        s2 = dict(allB_over_allM=float((np.array(R["allB"]["items"]) - tT)[Hh].mean() / gM))
        for l in sorted(set(_LAY.tolist())): s2[f"L{l}"] = dict(M=float((np.array(R[f"layer{l}_M"]["items"]) - tT)[Hh].mean()), B=float((np.array(R[f"layer{l}_B"]["items"]) - tT)[Hh].mean()))
        for p in ("q", "k", "v", "o", "gate", "up", "down"): s2[f"type_{p}"] = float((np.array(R[f"type_{p}_M"]["items"]) - tT)[Hh].mean())
        out[f"S2_{bg}"] = s2
        g = np.array(R["allM"]["items"]) - tT
        out[f"S4_{bg}"] = {c: float(g[C][CAT[C] == c].mean()) for c in ("fact", "style")} | dict(align_H=float(g[Hh].mean()))
    json.dump(out, open(os.path.join(ROOT, "runs", "score.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "maps"}, indent=1))


if __name__ == "__main__":
    dict(sets=cmd_sets, score=cmd_score)[sys.argv[1]]()
