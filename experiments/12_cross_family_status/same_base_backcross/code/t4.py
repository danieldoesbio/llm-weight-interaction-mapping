import sys, json, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
pr = load_pair(MP + "SmolLM2-360M", MP + "Qwen2.5-0.5B", "SmolLM2-360M", "Qwen2.5-0.5B", "/home/user/fr/cache", threads=1)
R, D = pr.R, pr.D
IT = json.load(open("/home/user/fr/items.json"))
ids = pr.W["ids"]["SmolLM2-360M"][pr.ev[:4]]
for name, hy in [("deletion", Hybrid(R, D, [pr.seg(15, 16, 0.0, "delta")])), ("state", Hybrid(R, D, [pr.seg(15, 16, 1.0, "state")]))]:
    full = hy.forward(ids[:, :22])
    C = {}; hA = hy.forward(ids[:, :20], C, True); hB = hy.forward(ids[:, 20:21], C, False); hC = hy.forward(ids[:, 21:22], C, False)
    print(name, "prefix diff", float((hA - full[:, :20]).abs().max()), "step1", float((hB[:, 0] - full[:, 20]).abs().max()), "step2", float((hC[:, 0] - full[:, 21]).abs().max()), "scale", float(full.abs().mean()))
    it = IT["TEST"]["ARITH"][:6]
    for x in it:
        p = [pr.bos] + R.tok(x["prompt"], add_special_tokens=False)["input_ids"]; t = torch.tensor([p])
        out = []
        for _ in range(5):
            nxt = R.head(hy.forward(t)[:, -1:]).argmax(-1); out.append(int(nxt)); t = torch.cat([t, nxt], 1)
        C = {}; h = hy.forward(torch.tensor([p]), C, True); out2 = []
        for _ in range(5):
            nxt = R.head(h[:, -1:]).argmax(-1); out2.append(int(nxt)); h = hy.forward(nxt, C, False)
        print("  ", x["answer"], repr(R.tok.decode(out)), repr(R.tok.decode(out2)))
