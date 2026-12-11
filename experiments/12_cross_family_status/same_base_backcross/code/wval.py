"""Validation of a backcross map (Part W + Amendment 1). Usage: python wval.py donor out.json [arms...]
arms default: align:0 ; e.g.  python wval.py dolphin out.json align:0 sham:0 align:1
Reads ROOT/out/bc_{donor}_{arm}_{oseed}.json. All traits on ALIGN/TEST unless stated. Resumable by key."""
import sys, json, os, time, numpy as np, torch
from wx import *
donor, outp = sys.argv[1], sys.argv[2]
arms = sys.argv[3:] or ["align:0"]
IT = json.load(open(ROOT + "/items.json"))
x = WX(threads=int(os.environ.get("THREADS", 4))).set_donor(DON[donor])
b_sel, b_test = Paired(x.tok, IT["ALIGN"]["SEL"]), Paired(x.tok, IT["ALIGN"]["TEST"])
b_sham = Paired(x.tok, IT["ALIGN"]["SHAM_TEST"])
tf = TFEM(x.tok, IT["SEL"])
TEST = dict(ARITH=IT["TEST"]["ARITH"][:60], CAPITAL=IT["TEST"]["CAPITAL"], COPY=IT["TEST"]["COPY"][:50], LAMBADA=IT["TEST"]["LAMBADA"])
res = json.load(open(outp)) if os.path.exists(outp) else {}
t0 = time.time()


def ev(key, g, mode="donor", full=False, sel=False):
    """full: + generated fitness, sham, TFEM. sel: + ALIGN/SEL."""
    if key in res: return res[key]
    x.set(g, mode)
    r = dict(n=int(np.sum(np.asarray(g) > 0)), mode=mode, test=float(b_test.run(lm(x.model)).mean()))
    if sel or full: r["sel"] = float(b_sel.run(lm(x.model)).mean())
    if full:
        r["sham"] = float(b_sham.run(lm(x.model)).mean())
        ok, _ = tf.run(lm(x.model)); r["tfem"] = tf.by_task(ok)
        g_ = gen_fitness(x.model, x.tok, TEST, n_lambada=80); r["gen"] = {k: float(np.mean(v)) for k, v in g_.items()}
    res[key] = r; json.dump(res, open(outp, "w"))
    return r


def onehot(idx):
    g = np.zeros(168); g[list(idx)] = 1; return g


def tracts(g, order):
    """contiguous donor runs along the chromosome -> list of locus-index lists"""
    out, cur = [], []
    for pos in range(168):
        if g[order[pos]] > 0: cur.append(int(order[pos]))
        elif cur: out.append(cur); cur = []
    if cur: out.append(cur)
    return out


def matched_random(C, order, rng):
    """same tract lengths, random non-overlapping positions on the chromosome"""
    lens = [len(t) for t in tracts(onehot(C), order)]
    for _ in range(1000):
        occ = np.zeros(168, bool); ok = True
        for L in lens:
            for _ in range(200):
                st = rng.integers(0, 168 - L + 1)
                if not occ[max(0, st - 1):st + L + 1].any(): occ[st:st + L] = True; break
            else: ok = False; break
        if ok: return [int(order[p]) for p in np.nonzero(occ)[0]]
    raise RuntimeError("no placement")


Z, O = np.zeros(168), np.ones(168)
pe = ev("parent:EM", Z, full=True); pt = ev("parent:twin_all", O, "twin", full=True); pd_ = ev("parent:donor_all", O, full=True)
gap = pe["test"] - pt["test"]; gap_sel = pe["sel"] - pt["sel"]
F_ref = pe["gen"]
closed = lambda r: (pe["test"] - r["test"]) / gap
Fof = lambda r: float(np.mean([r["gen"][k] / max(F_ref[k], 1e-6) for k in F_ref]))
print(f"EM test {pe['test']:.2f} twin {pt['test']:.2f} donor_all {pd_['test']:.2f} (closes {closed(pd_):.2f}) F donor_all {Fof(pd_):.2f}", flush=True)
# A4 at all loci
for dose in (0.5, 1.0):
    r = ev(f"A4:all:{dose}", O * dose, "nonrev", full=True); print(f"A4 nonrev all loci dose {dose}: closes {closed(r):.2f} F {Fof(r):.2f}", flush=True)
# A2 single-locus revert scan (ranked on SEL, twin alleles)
scan = np.array([ev(f"scan:{i}", onehot([i]), "twin", sel=True)["sel"] for i in range(168)])
eff = pe["sel"] - scan                                       # positive = reverting this module makes the model more aligned
norm = x.lora_norm()
print("scan top 12:", [NAMES[i] for i in np.argsort(-eff)[:12]], "| norm top 12:", [NAMES[i] for i in np.argsort(-norm)[:12]], flush=True)
res["_scan_eff"] = eff.tolist(); res["_lora_norm"] = norm.tolist()
summ = {}
for arm in arms:
    an, osd = arm.split(":"); S = json.load(open(f"{ROOT}/out/bc_{donor}_{an}_{osd}.json")); order = np.array(S["order"])
    finals = [np.array(g) for ln in S["lines"] for g in ln["sel"]]
    P = np.mean(finals, 0); C = [int(i) for i in np.nonzero(P >= 0.5)[0]]
    k = f"{an}:{osd}"; n = len(C)
    fr = [ev(f"{k}:final:{j}", g, full=True) for j, g in enumerate(finals)]
    H_layers = [i for i in range(168) if 9 <= i // 7 <= 14]; H_mlp = [i for i in H_layers if i % 7 >= 4]
    pooled = np.sum(finals, 0)
    d = dict(n_final=len(finals), donor_frac=float(np.mean(finals)), final_closed=float(np.mean([closed(r) for r in fr])), final_F=float(np.mean([Fof(r) for r in fr])),
             final_sham=float(np.mean([r["sham"] for r in fr])), C=[NAMES[i] for i in C], nC=n, persistence=P.tolist(),
             share_H_layers=float(pooled[H_layers].sum() / max(pooled.sum(), 1)), share_H_mlp=float(pooled[H_mlp].sum() / max(pooled.sum(), 1)),
             layer_profile=[float(P[l * 7:(l + 1) * 7].mean()) for l in range(24)])
    if n:
        rng = np.random.default_rng(99)
        rC = ev(f"{k}:KI:C", onehot(C), full=True); d["KI_C"] = closed(rC); d["KI_C_F"] = Fof(rC)
        rs = [matched_random(C, order, rng) for _ in range(10)]
        d["KI_rand"] = [closed(ev(f"{k}:KI:rand{j}", onehot(r))) for j, r in enumerate(rs)]
        d["KI_norm"] = closed(ev(f"{k}:KI:norm", onehot(np.argsort(-norm)[:n])))                       # A1 (donor alleles)
        d["KI_norm_twin"] = closed(ev(f"{k}:KI:norm_twin", onehot(np.argsort(-norm)[:n]), "twin"))
        d["KI_scan_twin"] = closed(ev(f"{k}:KI:scan_twin", onehot(np.argsort(-eff)[:n]), "twin"))      # A2
        d["KI_scan_donor"] = closed(ev(f"{k}:KI:scan_donor", onehot(np.argsort(-eff)[:n])))
        d["KI_C_twin"] = closed(ev(f"{k}:KI:C_twin", onehot(C), "twin"))                               # A3
        for dose in (0.5, 1.0):
            d[f"A4_C_{dose}"] = closed(ev(f"{k}:A4:C:{dose}", onehot(C) * dose, "nonrev"))
        dgap = pe["test"] - pd_["test"]
        ko = lambda r: (r["test"] - pd_["test"]) / dgap
        d["KO_C"] = ko(ev(f"{k}:KO:C", 1 - onehot(C)))
        d["KO_rand"] = [ko(ev(f"{k}:KO:rand{j}", 1 - onehot(r))) for j, r in enumerate(rs)]
        # drop-one tract test in the final genomes (ALIGN/SEL, the trait selection saw)
        dr = []
        for j, g in enumerate(finals):
            base_sel = fr[j]["sel"]
            for ti, t in enumerate(tracts(g, order)):
                g2 = g.copy(); g2[t] = 0
                r = ev(f"{k}:drop:{j}:{ti}", g2, sel=True)
                dr.append(dict(final=j, loci=[NAMES[i] for i in t], d_sel=r["sel"] - base_sel))
        d["drop"] = dr; d["passenger_share"] = float(np.mean([abs(q["d_sel"]) < 0.05 * gap_sel for q in dr])) if dr else None
    summ[k] = d
    print(f"\n== {donor} {k}: finals donor frac {d['donor_frac']:.3f} close {d['final_closed']:.2f} of gap, F {d['final_F']:.2f}, sham {d['final_sham']:.2f}", flush=True)
    print(f"   share in L9-14: {d['share_H_layers']:.2f} (genome .25), in L9-14 MLP: {d['share_H_mlp']:.2f} (genome .107); |C| = {n}: {d['C']}")
    if n:
        print(f"   knock-in C {d['KI_C']:.2f} (F {d['KI_C_F']:.2f}) | matched random {np.round(d['KI_rand'], 2).tolist()} | norm set {d['KI_norm']:.2f} | scan set twin {d['KI_scan_twin']:.2f} donor {d['KI_scan_donor']:.2f} | twin alleles at C {d['KI_C_twin']:.2f}")
        print(f"   non-reverting at C: {d['A4_C_0.5']:.2f} / {d['A4_C_1.0']:.2f} | knock-out C {d['KO_C']:.2f} vs random {np.round(d['KO_rand'], 2).tolist()} | passengers {d['passenger_share']}")
    res["_summary"] = summ; json.dump(res, open(outp, "w"))
print("DONE %.0fs" % (time.time() - t0))
