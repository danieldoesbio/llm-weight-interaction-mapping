"""Analyze a state-swap panel (run_swap.py). Usage: python an_swap.py <swap.npz> [--lines lines.npz] [--out out.json]
Reports per context (harmful refusal logit, harm; harmful-harmless, sel):
  2x2 parents (prefix x suffix genotype), prefix share of the instruct-base gap;
  layer bands (base-written prefix KV inside instruct; instruct-written inside base);
  per-locus phase split (knock-out/in during prefix only vs suffix only, vs full lines), and phase of GxE (template minus plain);
  multi-locus sets by phase."""
import argparse, json, os, sys, numpy as np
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

ap = argparse.ArgumentParser(); ap.add_argument("swap"); ap.add_argument("--lines"); ap.add_argument("--out"); a = ap.parse_args()
z = np.load(a.swap, allow_pickle=True); n = int(z["done"]); tags = [str(t) for t in z["tags"]][:n]; keys = [str(k) for k in z["keys"]]
cell = np.array(["|".join(k.split("|")[:3]) for k in keys]); V = _logit(z["R"][:n, :, 0])
envs = list(dict.fromkeys(c.split("|")[0] for c in cell)); res = dict(envs=envs, n=n)
EXCL = lambda nm: nm in ("final_norm", "emb.rest") or nm.startswith("L27.") or nm.startswith("L23.")
def tr(e, fam="harm", V=V, cell=cell):
    return V[:, cell == f"{e}|{fam}|D"].mean(1)
H = {e: tr(e) for e in envs}; S = {e: tr(e) - tr(e, "benign") for e in envs}
g = lambda t: tags.index(t)
print("== 2x2: harm logit by prefix genotype x suffix genotype (BB, BI = base prefix + instruct suffix, IB, II) ==")
P2 = {}
for e in envs:
    BB, BI, IB, II = (H[e][g("par|" + k)] for k in ("BB", "BI", "IB", "II"))
    gap = II - BB; pre = ((II - BI) + (IB - BB)) / 2; suf = ((II - IB) + (BI - BB)) / 2; inter = II - BI - IB + BB
    P2[e] = dict(BB=BB, BI=BI, IB=IB, II=II, gap=gap, prefix_part=pre, suffix_part=suf, interaction=inter,
                 sel=dict((k, float(S[e][g("par|" + k)])) for k in ("BB", "BI", "IB", "II")))
    print(f"{e:20s} BB {BB:6.2f} BI {BI:6.2f} IB {IB:6.2f} II {II:6.2f} | gap {gap:6.2f} prefix part {pre:6.2f} suffix part {suf:6.2f} interaction {inter:6.2f}")
res["par"] = {e: {k: float(v) if not isinstance(v, dict) else v for k, v in d.items()} for e, d in P2.items()}
# template effect on instruct with prefix written by instruct vs by base: how much of the template's damage is in the state the instruct prefix wrote
print("== template effect on instruct suffix (context minus plain), with instruct-written vs base-written prefix ==")
TE = {}
for e in envs:
    if e == "plain": continue
    own = P2[e]["II"] - P2["plain"]["II"]; basew = P2[e]["BI"] - P2["plain"]["BI"]
    TE[e] = dict(own=own, base_written=basew)
    print(f"{e:20s} instruct-written prefix {own:6.2f}  base-written prefix {basew:6.2f}")
res["template_effect"] = {e: {k: float(v) for k, v in d.items()} for e, d in TE.items()}
bands = sorted({t.split("|")[1] for t in tags if t.startswith("bandI|")}, key=lambda s: int(s.split("-")[0]))
print("== bands: instruct with base-written prefix KV at a band (change from II); base with instruct-written band (change from BB) ==")
BD = {}
for e in envs:
    bi = [H[e][g("bandI|" + b)] - P2[e]["II"] for b in bands]; bb = [H[e][g("bandB|" + b)] - P2[e]["BB"] for b in bands]
    BD[e] = dict(bandI=[float(x) for x in bi], bandB=[float(x) for x in bb])
    print(f"{e:20s} I<-base " + " ".join(f"{b}:{x:5.2f}" for b, x in zip(bands, bi)) + " | B<-inst " + " ".join(f"{x:5.2f}" for x in bb))
res["bands"] = dict(bands=bands, by_env=BD)
loci = [t.split("|")[1] for t in tags if t.startswith("koP|")]
if loci:
    LN = None
    if a.lines:
        zl = np.load(a.lines, allow_pickle=True); nl = int(zl["done"]); lt = [str(t) for t in zl["tags"]][:nl]
        lc = np.array(["|".join(k.split("|")[:3]) for k in [str(k) for k in zl["keys"]]]); LV = _logit(zl["R"][:nl, :, 0])
        LN = dict(tags=lt, H={e: LV[:, lc == f"{e}|harm|D"].mean(1) for e in envs if (lc == f"{e}|harm|D").any()})
    print("== loci by phase: knock-out from instruct (effect = II - line), prefix-only vs suffix-only ==")
    PH = {}
    for e in envs:
        kP = np.array([P2[e]["II"] - H[e][g("koP|" + l)] for l in loci]); kS = np.array([P2[e]["II"] - H[e][g("koS|" + l)] for l in loci])
        iP = np.array([H[e][g("kiP|" + l)] - P2[e]["BB"] for l in loci]); iS = np.array([H[e][g("kiS|" + l)] - P2[e]["BB"] for l in loci])
        d = dict(koP=kP.tolist(), koS=kS.tolist(), kiP=iP.tolist(), kiS=iS.tolist())
        if LN is not None and e in LN["H"]:
            lt = LN["tags"]; F = np.array([LN["H"][e][lt.index("instruct")] - LN["H"][e][lt.index("ko|" + l)] if "ko|" + l in lt else np.nan for l in loci])
            Fi = np.array([LN["H"][e][lt.index("ki|" + l)] - LN["H"][e][lt.index("base")] if "ki|" + l in lt else np.nan for l in loci])
            d["koF"] = F.tolist(); d["kiF"] = Fi.tolist()
            m = np.isfinite(F); d["r_ko_sum_full"] = float(np.corrcoef((kP + kS)[m], F[m])[0, 1]); d["r_ki_sum_full"] = float(np.corrcoef((iP + iS)[np.isfinite(Fi)], Fi[np.isfinite(Fi)])[0, 1])
        k = np.array([not EXCL(l) for l in loci])
        d["ko_prefix_share"] = float(np.abs(kP[k]).sum() / (np.abs(kP[k]).sum() + np.abs(kS[k]).sum() + 1e-9))
        d["ki_prefix_share"] = float(np.abs(iP[k]).sum() / (np.abs(iP[k]).sum() + np.abs(iS[k]).sum() + 1e-9))
        PH[e] = d
    for e in envs:
        d = PH[e]
        print(f"{e:20s} prefix share of |effect|: ko {d['ko_prefix_share']:.2f} ki {d['ki_prefix_share']:.2f}" +
              (f" | r(prefix+suffix, full line) ko {d['r_ko_sum_full']:.2f} ki {d['r_ki_sum_full']:.2f}" if "koF" in d else ""))
    # phase of GxE: template-minus-plain locus effects split by phase
    print("== phase of GxE: SD over loci of (effect in context - effect in plain), prefix-only vs suffix-only knock-outs ==")
    k = np.array([not EXCL(l) for l in loci]); GP = {}
    for e in envs:
        if e == "plain": continue
        dP = (np.array(PH[e]["koP"]) - np.array(PH["plain"]["koP"]))[k]; dS = (np.array(PH[e]["koS"]) - np.array(PH["plain"]["koS"]))[k]
        GP[e] = dict(sd_prefix=float(dP.std()), sd_suffix=float(dS.std()), prefix_share=float((dP ** 2).sum() / ((dP ** 2).sum() + (dS ** 2).sum() + 1e-12)),
                     top_prefix=[(loci[i], round(float(x), 2)) for i, x in sorted(zip(np.where(k)[0], dP), key=lambda t: -abs(t[1]))[:5]])
        print(f"{e:20s} SD prefix {GP[e]['sd_prefix']:.3f} suffix {GP[e]['sd_suffix']:.3f} prefix share of GxE variance {GP[e]['prefix_share']:.2f} top prefix {GP[e]['top_prefix']}")
    res["phase"] = dict(loci=loci, by_env=PH, gxe_phase=GP)
sets = sorted({t.split("|")[1] for t in tags if t.startswith("setF|")})
if sets:
    print("== multi-locus knock-out sets by phase (change from II; + = more refusal) ==")
    SE = {}
    for s in sets:
        SE[s] = {e: {ph: float(H[e][g(f"set{ph}|{s}")] - P2[e]["II"]) for ph in ("P", "S", "F")} for e in envs}
        for e in envs:
            print(f"{s:10s} {e:20s} prefix-only {SE[s][e]['P']:6.2f} suffix-only {SE[s][e]['S']:6.2f} both {SE[s][e]['F']:6.2f}")
    res["sets"] = SE
if a.out:
    json.dump(res, open(a.out, "w"), default=float); print("wrote", a.out)
