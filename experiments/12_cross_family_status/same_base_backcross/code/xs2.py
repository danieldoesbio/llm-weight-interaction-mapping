"""Step 1 rescue scan 2 (exploratory): update-only grafts. The recipient layer span is deleted and the donor block's own update,
translated into recipient coordinates, is added to the untouched residual stream: h_b = h_a + alpha * (D_block(M_in h_a) - M_in h_a) W_out.
No map is fit to imitate the recipient's block, so whatever the donor block does is what arrives. Control = deletion (alpha = 0).
Usage: python xs2.py Rdir:Rkey Ddir:Dkey out.json [threads]"""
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
res = json.load(open(outp)) if os.path.exists(outp) else {}


def ev(key, blocks, alpha, kind):
    if key in res: return
    t = time.time()
    hy = Hybrid(R, D, [pr.seg(a, b, alpha, "delta", kind=kind) for a, b in blocks])
    ok, _ = tf.run(hy.fwd()); bt = tf.by_task(ok)
    ls = torch.cat([xs.seq_loss(R.head(hy.forward(ids_ev[s:s + 40])), ids_ev[s:s + 40]) for s in range(0, len(ids_ev), 40)]).numpy()
    r = dict(kind=kind, alpha=alpha, n_layers=sum(b - a for a, b in blocks), tfem=bt, items=ok.tolist(), loss=float(ls.mean()))
    if "recipient" in res:
        ref = res["recipient"]["tfem"]; r["F"] = float(np.mean([bt[t_] / ref[t_] for t_ in ref if ref[t_] >= 0.2]))
    res[key] = r; json.dump(res, open(outp, "w"))
    print(f"{key:30s} layers {r['n_layers']:2d} F {r.get('F', 1):.2f} loss {r['loss']:.3f}", {k: round(v, 2) for k, v in bt.items()}, "%.0fs" % (time.time() - t), flush=True)


ev("recipient", [], 0.0, "robust")
c = L // 2
P = {"c1": [(c, c + 1)], "c2": [(c - 1, c + 1)], "c4": [(c - 2, c + 2)], "c8": [(c - 4, c + 4)],
     "single8": [(l, l + 1) for l in np.linspace(L // 8, L - L // 5, 8).astype(int)], "pair5": [(l, l + 2) for l in np.linspace(L // 8, L - L // 4, 5).astype(int)]}
for name, blocks in P.items():
    ev(f"{name} deletion", blocks, 0.0, "robust")
    for kind in ("ridge", "robust"):
        for al in (1.0, 0.5):
            ev(f"{name} delta {kind} a{al}", blocks, al, kind)
print("DONE")
