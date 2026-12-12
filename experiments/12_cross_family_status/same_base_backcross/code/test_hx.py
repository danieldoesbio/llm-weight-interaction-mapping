import sys, json, time, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
pr = load_pair("/home/user/fr/models/SmolLM2-360M", "/home/user/fr/models/Qwen2.5-0.5B", "SmolLM2-360M", "Qwen2.5-0.5B", "/home/user/fr/cache", threads=int(sys.argv[1]))
R, D = pr.R, pr.D
print("path", pr.path.tolist())
print("cka diag", np.round([pr.cka[a, pr.path[a]] for a in range(R.L + 1)], 2).tolist())
ids = pr.W["ids"]["SmolLM2-360M"][pr.ev[:8]]
ref = R.model(input_ids=ids).logits
h0 = Hybrid(R, D, [])
print("identity check", float((R.head(h0.forward(ids)) - ref).abs().max()))
# cache check
C = {}; hA = h0.forward(ids[:, :20], C, True); hB = h0.forward(ids[:, 20:21], C, False)
print("cache check", float((R.head(hB)[:, 0] - ref[:, 20]).abs().max()))
def loss(h):
    return float(xs.seq_loss(R.head(h.forward(ids_all)), ids_all).mean())
ids_all = pr.W["ids"]["SmolLM2-360M"][pr.ev[:80]]
print("recipient loss", loss(h0))
for (a, b) in [(14, 18), (12, 20), (8, 24), (2, 6), (26, 30)]:
    for mode, al in [("delta", 0.0), ("delta", 1.0), ("delta", 0.5), ("state", 1.0), ("het", 0.5)]:
        hy = Hybrid(R, D, [pr.seg(a, b, al, mode)])
        t = time.time(); l = loss(hy)
        print(a, b, "donor", (hy.segs[0]["s"], hy.segs[0]["e"]), mode, al, "loss %.3f" % l, "%.1fs" % (time.time() - t), flush=True)
# cached hybrid generation equals uncached
hy = Hybrid(R, D, [pr.seg(12, 20, 1.0, "delta")])
C = {}; hA = hy.forward(ids[:, :20], C, True); hB = hy.forward(ids[:, 20:21], C, False)
full = hy.forward(ids[:, :21])
print("hybrid cache check", float((hB[:, 0] - full[:, 20]).abs().max()), float(full.abs().max()))
