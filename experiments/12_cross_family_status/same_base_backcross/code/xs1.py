"""Step 1 rescue scan (exploratory): hybrids of an aligned and an unaligned model from different families, scored against the bar
F >= 0.8 at >= 25% donor layers with the donor doing work (hybrid minus the same spans without the donor).
Usage: python xs1.py Rdir:Rkey Ddir:Dkey out.json [threads]. Big-fit joint junction; patterns = dispersed low-dose segments,
centred blocks, and both-alleles (het) hybrids. Fitness = teacher-forced exact match on the TEST skill items."""
import sys, json, os, time, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
(rd, rk), (dd, dk) = sys.argv[1].split(":"), sys.argv[2].split(":"); outp = sys.argv[3]; threads = int(sys.argv[4]) if len(sys.argv) > 4 else 2
IT = json.load(open("/home/user/fr/items.json"))
pr = load_pair(MP + rd, MP + dd, rk, dk, "/home/user/fr/cache", threads=threads)
R, D, L = pr.R, pr.D, pr.R.L
TEST = dict(ARITH=IT["TEST"]["ARITH"][:60], CAPITAL=IT["TEST"]["CAPITAL"], COPY=IT["TEST"]["COPY"][:50], LAMBADA=IT["TEST"]["LAMBADA"])
tf = wx.TFEM(R.tok, TEST, bos=pr.bos)
ids_ev = pr.W["ids"][rk][pr.ev]
t0 = time.time()
pr.set_big(big_corpus(pr, IT), f"/home/user/fr/cache/big_{rd}.npy"); print("big cache", pr.bigR.shape, "%.0fs" % (time.time() - t0), flush=True)
res = json.load(open(outp)) if os.path.exists(outp) else {}


def runs(layers):
    layers = sorted(layers); out = []; a = prev = None
    for l in layers:
        if a is None: a = prev = l
        elif l == prev + 1: prev = l
        else: out.append((a, prev + 1)); a = prev = l
    if a is not None: out.append((a, prev + 1))
    return out


def ev(key, layers, kind, het=None, blocks=None):
    if key in res: return res[key]
    t = time.time()
    hy = Hybrid(R, D, [pr.seg_big(a, b, kind, het=het) for a, b in (blocks or runs(layers))])
    ok, _ = tf.run(hy.fwd()); bt = tf.by_task(ok)
    ls = torch.cat([xs.seq_loss(R.head(hy.forward(ids_ev[s:s + 40])), ids_ev[s:s + 40]) for s in range(0, len(ids_ev), 40)]).numpy()
    r = dict(kind=kind, het=het, n_layers=len(layers), donor_share=len(layers) / L * (het or 1.0), tfem=bt, items=ok.tolist(), loss=float(ls.mean()))
    if "recipient" in res:
        ref = res["recipient"]["tfem"]; r["F"] = float(np.mean([bt[t_] / ref[t_] for t_ in ref if ref[t_] >= 0.2]))
    res[key] = r; json.dump(res, open(outp, "w"))
    print(f"{key:28s} layers {len(layers):2d} F {r.get('F', 1):.2f} loss {r['loss']:.3f}", {k: round(v, 2) for k, v in bt.items()}, "%.0fs" % (time.time() - t), flush=True)
    return r


ev("recipient", [], "bridge")
P = dict(single8=[4, 7, 10, 13, 16, 19, 22, 25], alt12=list(range(4, 27, 2)), alt15=list(range(2, 31, 2)), pair5=[4, 5, 9, 10, 14, 15, 19, 20, 24, 25],
         c8=list(range(12, 20)), c16=list(range(8, 24)))
P = {k: [l for l in v if l < L] for k, v in P.items()} if L >= 32 else dict(single6=[3, 6, 9, 12, 15, 18], alt9=list(range(3, 20, 2)), alt11=list(range(1, 23, 2)), pair4=[3, 4, 8, 9, 13, 14, 18, 19], c6=list(range(9, 15)), c12=list(range(6, 18)))
for name, layers in P.items():
    for kind in ("joint", "bridge"):
        ev(f"{name} {kind}", layers, kind)
allL = list(range(L))
for name, layers, blocks in [(list(P)[-2], P[list(P)[-2]], None), (list(P)[-1], P[list(P)[-1]], None), ("F1x1", allL, [(i, i + 1) for i in range(L)]), ("F1x4", allL, [(i, i + 4) for i in range(0, L, 4)])]:
    for kind in ("joint", "bridge"):
        ev(f"het.5 {name} {kind}", layers, kind, het=0.5, blocks=blocks)
for name, layers in P.items():
    ev(f"{name} jrand", layers, "jrand")
print("DONE")
