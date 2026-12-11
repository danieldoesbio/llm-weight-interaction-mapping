"""Pilot (disclosed in the prereg): parent fitness and a handful of mid-stack hybrids, both directions."""
import sys, json, time, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
IT = json.load(open("/home/user/fr/items.json"))
M = {"SmolLM2-360M": "/home/user/fr/models/SmolLM2-360M", "Qwen2.5-0.5B": "/home/user/fr/models/Qwen2.5-0.5B"}
rn, dn = sys.argv[1], sys.argv[2]
pr = load_pair(M[rn], M[dn], rn, dn, "/home/user/fr/cache", threads=int(sys.argv[3]))
R, D = pr.R, pr.D
print("R", rn, "D", dn, "path", pr.path.tolist(), flush=True)
ids = pr.W["ids"][rn][pr.ev]; reg = np.array(pr.W["register"])[pr.ev]
ft = wx.FirstTok(R.tok, IT["SEL"], bos=pr.bos)
def ev(name, hy, gen=True):
    t = time.time()
    ls = torch.cat([xs.seq_loss(R.head(hy.forward(ids[s:s + 40])), ids[s:s + 40]) for s in range(0, len(ids), 40)]).numpy()
    ok, lp = ft.run(hy.fwd()); t1 = time.time() - t
    g = gen_fitness_h(hy, R.tok, IT["TEST"], pr.bos, wx.score) if gen else {}
    print(name, "loss ts %.3f wk %.3f | ft" % (ls[reg == "ts"].mean(), ls[reg == "wk"].mean()), {t_: round(float(ok[ft.task == t_].mean()), 2) for t_ in ("ARITH", "CAPITAL", "COPY", "LAMBADA")},
          "| gen", {k: round(float(np.mean(v)), 3) for k, v in g.items()}, "times %.0f %.0f" % (t1, time.time() - t - t1), flush=True)
ev("recipient", Hybrid(R, D, []))
L = R.L
for fr in (0.5, 0.25):
    w = int(round(fr * L)); a = (L - w) // 2; b = a + w
    ev(f"deletion [{a},{b})", Hybrid(R, D, [pr.seg(a, b, 0.0, "delta")]), gen=fr == 0.5)
    ev(f"state [{a},{b})", Hybrid(R, D, [pr.seg(a, b, 1.0, "state")]))
    ev(f"delta [{a},{b})", Hybrid(R, D, [pr.seg(a, b, 1.0, "delta")]), gen=False)
