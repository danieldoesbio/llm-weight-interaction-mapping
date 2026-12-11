"""FB: backcross on skill fitness in a cross-family (or seed-twin) pair, joint junction (FBPREG.md).
Genome = one 0/1 call per recipient layer (1 = that layer lies in a span replaced by the donor block via the joint junction).
Generation 1 = recombinants of the all-donor genome x recipient (Poisson(1.5) crossovers, at least 1); later generations =
recombinants of the kept individuals x recipient. Arms: select (keep the 2 fittest of 6 on SEL skills, teacher-forced exact
match) and neutral (keep 2 at random). Every kept selected genome also gets NM position-shuffled matches (same donor segment
lengths, random positions) and a no-donor version (same spans, bypass only). All reported fitness is TEST TFEM.
Usage: python fb.py Rdir:Rkey Ddir:Dkey out.json K G w_map [threads]   (w_map = segment length of the single-segment position map)"""
import sys, json, os, time, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
(rn, rk), (dn, dk) = sys.argv[1].split(":"), sys.argv[2].split(":"); outp = sys.argv[3]; K, G, WM = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); threads = int(sys.argv[7]) if len(sys.argv) > 7 else 2
M, N, LAM, NM = 6, 2, 1.5, 2
t0 = time.time()
IT = json.load(open("/home/user/fr/items.json"))
pr = load_pair(MP + rn, MP + dn, rk, dk, "/home/user/fr/cache", threads=threads)
R, D, L = pr.R, pr.D, pr.R.L
TEST = dict(ARITH=IT["TEST"]["ARITH"][:60], CAPITAL=IT["TEST"]["CAPITAL"], COPY=IT["TEST"]["COPY"][:50], LAMBADA=IT["TEST"]["LAMBADA"])
tf_sel, tf_test = wx.TFEM(R.tok, IT["SEL"], bos=pr.bos), wx.TFEM(R.tok, TEST, bos=pr.bos)
S = json.load(open(outp)) if os.path.exists(outp) else dict(R=rn, D=dn, params=dict(K=K, M=M, N=N, G=G, LAM=LAM, NM=NM, WM=WM), ref=None, cache={}, map={},
                                                              lines={a: [dict(gen=0, sel=[[1] * L], hist=[]) for _ in range(K)] for a in ("select", "neutral")})
save = lambda: json.dump(S, open(outp, "w"))


def runs(g):
    out, a = [], None
    for k in list(range(L)) + [L]:
        on = k < L and g[k] > 0
        if on and a is None: a = k
        if not on and a is not None: out.append((a, k)); a = None
    return out


def hyb(g, kind):
    return Hybrid(R, D, [pr.seg(a, b, 1.0, "state", kind="joint") if kind == "joint" else pr.bridge_seg(a, b) for a, b in runs(g)])


def score(g, kind="joint", test=True):
    """-> dict(sel=F on SEL, test=F on TEST, by-task TFEM); F = mean over the tasks with recipient accuracy >= 0.2 of acc / recipient acc"""
    k = kind[0] + "".join(map(str, g))
    c = S["cache"].get(k, {})
    h = None
    if "sel_bt" not in c:
        h = hyb(g, kind); ok, _ = tf_sel.run(h.fwd()); c["sel_bt"] = tf_sel.by_task(ok)
    if test and "test_bt" not in c:
        h = h or hyb(g, kind); ok, _ = tf_test.run(h.fwd()); c["test_bt"] = tf_test.by_task(ok)
    S["cache"][k] = c
    if S["ref"] is not None:
        for s in ("sel", "test"):
            if s + "_bt" in c:
                ts = [t for t in S["ref"][s] if S["ref"][s][t] >= 0.2]
                c[s] = float(np.mean([c[s + "_bt"][t] / S["ref"][s][t] for t in ts]))
    return c


def recombine(par, rng):
    n = max(1, rng.poisson(LAM)); cuts = np.sort(rng.choice(np.arange(1, L), min(n, L - 1), replace=False))
    take = np.zeros(L, bool); ph = rng.random() < 0.5; prev = 0
    for c in list(cuts) + [L]:
        take[prev:c] = ph; ph = not ph; prev = c
    return (np.array(par) * take).astype(int)


def matched(g, rng):
    """same donor segment lengths at random non-touching positions"""
    lens = [b - a for a, b in runs(g)]
    for _ in range(2000):
        occ = np.zeros(L, bool); ok = True
        for ln in rng.permutation(lens):
            for _ in range(200):
                st = rng.integers(0, L - ln + 1)
                if not occ[max(0, st - 1):st + ln + 1].any(): occ[st:st + ln] = True; break
            else: ok = False; break
        if ok: return occ.astype(int)
    return None


if S["ref"] is None:
    c = score([0] * L); S["ref"] = dict(sel=c["sel_bt"], test=c["test_bt"]); S["cache"] = {}; print("recipient", S["ref"], flush=True); save()
# single-segment position map (joint and bridge), run first
for a in range(0, L - WM + 1, WM):
    g = [1 if a <= i < a + WM else 0 for i in range(L)]
    if str(a) not in S["map"]:
        S["map"][str(a)] = dict(joint=score(g)["test"], bridge=score(g, "bridge")["test"]); save()
        print("map a%d w%d joint %.2f bridge %.2f %.0fs" % (a, WM, S["map"][str(a)]["joint"], S["map"][str(a)]["bridge"], time.time() - t0), flush=True)
for g_ in range(G):
    for arm in ("select", "neutral"):
        for li, ln in enumerate(S["lines"][arm]):
            if ln["gen"] != g_: continue
            rng = np.random.default_rng([li, g_, 7 if arm == "select" else 8])
            pars = ln["sel"]
            off = [recombine(pars[rng.integers(len(pars))], rng) for _ in range(M)]
            if arm == "select":
                sc = [score(g, test=False)["sel"] for g in off]; keep = [off[i] for i in np.argsort(sc)[::-1][:N]]
            else:
                keep = [off[i] for i in rng.choice(M, N, replace=False)]
            rec = []
            for g in keep:
                c = score(g); d = dict(g="".join(map(str, g)), donor_frac=float(np.mean(g)), F_sel=c["sel"], F=c["test"], bt=c["test_bt"])
                if arm == "select" and sum(g) > 0:
                    d["F_bridge"] = score(g, "bridge")["test"]                       # same spans, no donor block
                    ms = [matched(g, rng) for _ in range(NM)]
                    d["matched"] = [dict(g="".join(map(str, m)), F=score(m)["test"]) for m in ms if m is not None]
                rec.append(d)
            ln["gen"] += 1; ln["sel"] = [g.tolist() for g in keep]; ln["hist"].append(rec)
            print(arm, "line", li, "gen", ln["gen"], [(r["g"], "F %.2f" % r["F"], "bridge %.2f" % r.get("F_bridge", -1), "matched " + "/".join("%.2f" % m["F"] for m in r.get("matched", []))) for r in rec], "%.0fs" % (time.time() - t0), flush=True)
            save()
print("DONE")
