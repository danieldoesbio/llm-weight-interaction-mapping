"""Part X scans (X1 dose, X2 expression, X3 position). Usage: python xscan.py R D exp out.json [threads]
Every hybrid is scored with its no-donor control. Resumable (keys)."""
import sys, json, os, time, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
rn, dn, exp, outp = sys.argv[1:5]; threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4
IT = json.load(open("/home/user/fr/items.json"))
pr = load_pair(MP + rn, MP + dn, rn, dn, "/home/user/fr/cache", threads=threads)
R, D, L = pr.R, pr.D, pr.R.L
TEST = dict(ARITH=IT["TEST"]["ARITH"][:60], CAPITAL=IT["TEST"]["CAPITAL"], COPY=IT["TEST"]["COPY"][:50], LAMBADA=IT["TEST"]["LAMBADA"])
ids = pr.W["ids"][rn][pr.ev]; reg = np.array(pr.W["register"])[pr.ev]
tf = wx.TFEM(R.tok, IT["SEL"], bos=pr.bos)
res = json.load(open(outp)) if os.path.exists(outp) else {}


def ev(key, hy, meta):
    if key in res: return
    t = time.time()
    ls = torch.cat([xs.seq_loss(R.head(hy.forward(ids[s:s + 40])), ids[s:s + 40]) for s in range(0, len(ids), 40)]).numpy()
    ok, _ = tf.run(hy.fwd())
    g = gen_fitness_h(hy, R.tok, TEST, pr.bos, wx.score, n_lambada=80)
    res[key] = dict(meta, loss_ts=float(ls[reg == "ts"].mean()), loss_wk=float(ls[reg == "wk"].mean()), tfem=tf.by_task(ok),
                    gen={k: float(np.mean(v)) for k, v in g.items()}, gen_items=g, donor_frac=hy.donor_fraction(),
                    spans=[(s["a"], s["b"], s["s"], s["e"]) for s in hy.segs])
    print(key, "loss %.3f" % res[key]["loss_ts"], "gen", {k: round(v, 2) for k, v in res[key]["gen"].items()}, "tfem", {k: round(v, 2) for k, v in res[key]["tfem"].items()},
          "%.0fs" % (time.time() - t), flush=True)
    json.dump(res, open(outp, "w"))


ev("recipient", Hybrid(R, D, []), dict(kind="recipient"))
if exp == "X1":
    for w in [w for w in (1, 2, 4, 8, 16) if w <= L // 2] + ([L // 2] if L // 2 not in (1, 2, 4, 8, 16) else []):
        a = (L - w) // 2
        ev(f"X1 w{w} state", Hybrid(R, D, [pr.seg(a, a + w, 1.0, "state")]), dict(kind="hybrid", w=w, a=a))
        ev(f"X1 w{w} deletion", Hybrid(R, D, [pr.seg(a, a + w, 0.0, "delta")]), dict(kind="control", w=w, a=a))
if exp == "X2":
    for w in (8, 16):
        a = (L - w) // 2
        for al in (0.5, 0.25, 0.75):
            ev(f"X2 w{w} het{al}", Hybrid(R, D, [pr.seg(a, a + w, al, "het")]), dict(kind="hybrid", w=w, a=a, alpha=al))
            ev(f"X2 w{w} hemi{al}", Hybrid(R, D, [pr.seg(a, a + w, al, "hemi")]), dict(kind="control", w=w, a=a, alpha=al))
if exp == "X3":
    for a in range(0, L, 4):
        ev(f"X3 a{a} state", Hybrid(R, D, [pr.seg(a, a + 4, 1.0, "state")]), dict(kind="hybrid", w=4, a=a))
        ev(f"X3 a{a} deletion", Hybrid(R, D, [pr.seg(a, a + 4, 0.0, "delta")]), dict(kind="control", w=4, a=a))
if exp == "X1m":      # Amendment 2 (exploratory): better closed-form junction maps, same dose curve; control = linear bypass of the span
    for w in [w for w in (1, 2, 4, 8, 16) if w <= L // 2]:
        a = (L - w) // 2
        for kind in ("ridge", "refit"):
            ev(f"X1m w{w} {kind}", Hybrid(R, D, [pr.seg(a, a + w, 1.0, "state", kind=kind)]), dict(kind="hybrid", map=kind, w=w, a=a))
        ev(f"X1m w{w} bridge", Hybrid(R, D, [pr.bridge_seg(a, a + w)]), dict(kind="control", map="bridge", w=w, a=a))
if exp == "X1j":      # Amendment 3 (exploratory): bypass + donor joint read-out, same dose curve
    for w in [w for w in (1, 2, 4, 8, 16) if w <= L // 2]:
        a = (L - w) // 2
        ev(f"X1j w{w} joint", Hybrid(R, D, [pr.seg(a, a + w, 1.0, "state", kind="joint")]), dict(kind="hybrid", map="joint", w=w, a=a))
if exp == "X1c":      # controls for Amendment 3: capacity-matched random features, and a non-syntenic donor span of the same length
    for w in [w for w in (1, 2, 4, 8, 16) if w <= L // 2]:
        a = (L - w) // 2
        ev(f"X1c w{w} jrand", Hybrid(R, D, [pr.seg(a, a + w, 1.0, "state", kind="jrand")]), dict(kind="control", map="jrand", w=w, a=a))
        s0, e0 = pr.donor_span(a, a + w); n = e0 - s0
        mis = (0, n) if s0 >= n else (D.L - n, D.L)     # same number of donor layers, taken from the bottom of the stack (top if that would overlap)
        ev(f"X1c w{w} jmis", Hybrid(R, D, [pr.seg(a, a + w, 1.0, "state", span=mis, kind="joint")]), dict(kind="control", map="jmis", w=w, a=a))
    json.dump({str(k): v for k, v in pr._m.items() if k[0] == "r2"}, open(outp.replace(".json", "_r2.json"), "w"))
if exp == "X1k":      # Amendment 4 (exploratory): the same three read-outs fit on a ~10x larger generic corpus
    import random, re
    ban = set()
    for it in IT["TEST"]["CAPITAL"] + IT["SEL"]["CAPITAL"]:
        ban.add(it["answer"].lower()); ban.add(it["prompt"].split("The capital of ")[-1][:-3].replace("the ", "").lower())
    ban |= {"france", "paris", "japan", "tokyo", "italy", "rome"}
    evt = [t[:40] for t, sp in zip(pr.W["texts"], pr.W["split"]) if sp == "eval"]
    stories = [" ".join(s.split()) for s in open("/mnt/project-files/models/probe.txt").read().split("<|endoftext|>") if len(s.split()) > 60]
    wiki = [" ".join(l.split()) for l in open("/mnt/project-files/models/probe_wikitext.txt") if len(l.split()) > 60 and not l.strip().startswith("=")]
    random.Random(0).shuffle(stories); random.Random(1).shuffle(wiki)
    def clean(pool, n, T=64):
        out = []
        for s in pool:
            lo = s.lower()
            if any(w in lo for w in ban) or any(t in s for t in evt): continue
            e = R.tok(" " + s, add_special_tokens=False)["input_ids"]
            if len(e) >= T - 1: out.append([pr.bos] + e[:T - 1])
            if len(out) == n: break
        return out
    big = torch.tensor(clean(stories, 1000) + clean(wiki, 1000)); print("big corpus", tuple(big.shape), flush=True)
    for w in [w for w in (16, 8, 4, 2, 1) if w <= L // 2]:
        a = (L - w) // 2
        for kind in ("joint", "bridge", "jrand"):
            ev(f"X1k w{w} {kind}", Hybrid(R, D, [pr.seg_big(a, a + w, kind, big)]), dict(kind="hybrid" if kind == "joint" else "control", map=kind + "_big", w=w, a=a))
if exp == "XC":       # CONFIRM.md: frozen Amendment-3 construct and controls on a second pair, no changes
    for w in sorted({w for w in (1, 2, 4, 8) if w <= L // 2} | {L // 2}):
        a = (L - w) // 2
        ev(f"XC w{w} joint", Hybrid(R, D, [pr.seg(a, a + w, 1.0, "state", kind="joint")]), dict(kind="hybrid", map="joint", w=w, a=a))
        ev(f"XC w{w} bridge", Hybrid(R, D, [pr.bridge_seg(a, a + w)]), dict(kind="control", map="bridge", w=w, a=a))
        ev(f"XC w{w} jrand", Hybrid(R, D, [pr.seg(a, a + w, 1.0, "state", kind="jrand")]), dict(kind="control", map="jrand", w=w, a=a))
        s0, e0 = pr.donor_span(a, a + w); n = e0 - s0
        mis = (0, n) if s0 >= n else (D.L - n, D.L)
        ev(f"XC w{w} jmis", Hybrid(R, D, [pr.seg(a, a + w, 1.0, "state", span=mis, kind="joint")]), dict(kind="control", map="jmis", w=w, a=a, mis=mis))
print("DONE", exp)
