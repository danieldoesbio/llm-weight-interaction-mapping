import sys, json, numpy as np, torch, time
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
pr = load_pair(MP + "pythia-160m", MP + "pythia-160m-seed1", "pythia-160m", "pythia-160m-seed1", "/home/user/fr/cache", threads=1)
R, D = pr.R, pr.D
IT = json.load(open("/home/user/fr/items.json"))
print("path", pr.path.tolist(), "bos", pr.bos)
ids = pr.W["ids"]["pythia-160m"][pr.ev[:8]]
ref = R.model(input_ids=ids).logits
h0 = Hybrid(R, D, [])
print("identity", float((R.head(h0.forward(ids)) - ref).abs().max()))
hy = Hybrid(R, D, [pr.seg(4, 8, 1.0, "state")])
full = hy.forward(ids[:, :22]); C = {}; hA = hy.forward(ids[:, :20], C, True); hB = hy.forward(ids[:, 20:21], C, False); hC = hy.forward(ids[:, 21:22], C, False)
print("cache", float((hB[:, 0] - full[:, 20]).abs().max()), float((hC[:, 0] - full[:, 21]).abs().max()), float(full.abs().mean()))
tf = wx.TFEM(R.tok, IT["SEL"], bos=pr.bos)
for nm, h in [("recipient", h0), ("donor-as-recipient?", None), ("state[4,8)", hy), ("del[4,8)", Hybrid(R, D, [pr.seg(4, 8, 0.0, "delta")]))]:
    if h is None: continue
    ok, _ = tf.run(h.fwd()); print(nm, tf.by_task(ok), "loss", float(xs.seq_loss(R.head(h.forward(ids)), ids).mean()))
