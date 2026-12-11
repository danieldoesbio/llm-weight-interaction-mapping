"""Step 1 rescue scan 3 (exploratory): sequentially fitted junctions (each junction fit on the hybrid's own upstream states).
Usage: python xs3.py Rdir:Rkey Ddir:Dkey out.json patterns [threads]
patterns = comma list of name[:het] from the built-in table; each is run as joint and bridge."""
import sys, json, os, time, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
(rd, rk), (dd, dk) = sys.argv[1].split(":"), sys.argv[2].split(":"); outp = sys.argv[3]; pats = sys.argv[4].split(","); threads = int(sys.argv[5]) if len(sys.argv) > 5 else 2
kinds = sys.argv[6].split(",") if len(sys.argv) > 6 else ["joint", "bridge"]
IT = json.load(open("/home/user/fr/items.json"))
pr = load_pair(MP + rd, MP + dd, rk, dk, "/home/user/fr/cache", threads=threads)
R, D, L = pr.R, pr.D, pr.R.L
TEST = dict(ARITH=IT["TEST"]["ARITH"][:60], CAPITAL=IT["TEST"]["CAPITAL"], COPY=IT["TEST"]["COPY"][:50], LAMBADA=IT["TEST"]["LAMBADA"])
tf = wx.TFEM(R.tok, TEST, bos=pr.bos)
ids_ev = pr.W["ids"][rk][pr.ev]
pr.set_big(big_corpus(pr, IT), f"/home/user/fr/cache/big_{rd}.npy")
res = json.load(open(outp)) if os.path.exists(outp) else {}
c = L // 2
TAB = {"single8": [(l, l + 1) for l in (4, 7, 10, 13, 16, 19, 22, 25)], "alt12": [(l, l + 1) for l in range(4, 27, 2)], "alt15": [(l, l + 1) for l in range(2, 31, 2)],
       "pair5": [(l, l + 2) for l in (4, 9, 14, 19, 24)], "c8": [(c - 4, c + 4)], "c16": [(c - 8, c + 8)], "quad4": [(l, l + 4) for l in (2, 10, 18, 26)], "quad2": [(6, 10), (18, 22)],
       "F1x1": [(i, i + 1) for i in range(L)], "F1x2": [(i, i + 2) for i in range(0, L, 2)], "F1x4": [(i, i + 4) for i in range(0, L, 4)], "F1x8": [(i, i + 8) for i in range(0, L, 8)],
       "int1": [(i, i + 1) for i in range(4, L - 4)], "int4": [(i, i + 4) for i in range(4, L - 4, 4)]}
TAB = {k: [(a, b) for a, b in v if b <= L] for k, v in TAB.items()}


def ev(key, segs, meta):
    t = time.time()
    hy = Hybrid(R, D, segs)
    ok, _ = tf.run(hy.fwd()); bt = tf.by_task(ok)
    ls = torch.cat([xs.seq_loss(R.head(hy.forward(ids_ev[s:s + 40])), ids_ev[s:s + 40]) for s in range(0, len(ids_ev), 40)]).numpy()
    r = dict(meta, tfem=bt, items=ok.tolist(), loss=float(ls.mean()))
    if "recipient" in res:
        ref = res["recipient"]["tfem"]; r["F"] = float(np.mean([bt[t_] / ref[t_] for t_ in ref if ref[t_] >= 0.2]))
    res[key] = r; json.dump(res, open(outp, "w"))
    print(f"{key:28s} layers {meta.get('n_layers', 0):2d} share {meta.get('donor_share', 0):.2f} F {r.get('F', 1):.3f} loss {r['loss']:.3f}", {k: round(v, 2) for k, v in bt.items()}, "%.0fs" % (time.time() - t), flush=True)
    return hy


if "recipient" not in res: ev("recipient", [], {})
for pt in pats:
    name, het = (pt.split(":") + [None])[:2]; het = float(het) if het else None
    blocks = TAB[name]; nl = sum(b - a for a, b in blocks)
    for kind in kinds:
        key = f"seq {pt} {kind}"
        if key in res: continue
        t = time.time(); segs = pr.seq_fit(blocks, kind, het=het); print(f"fit {key} %.0fs" % (time.time() - t), flush=True)
        ev(key, segs, dict(kind=kind, het=het, n_layers=nl, donor_share=nl / L * (het or 1.0), blocks=blocks))
        torch.save([{k: (v.state_dict() if isinstance(v, torch.nn.Module) else v) for k, v in sg.items() if k in ("a", "b", "s", "e", "m_out", "bridge", "het")} for sg in segs], outp.replace(".json", f".{pt.replace(':', '_')}.{kind}.pt"))
print("DONE")
