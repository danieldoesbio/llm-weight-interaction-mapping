"""Junction diagnostic: how well does each construct reproduce the recipient's own exit state h_b, on generic eval windows
versus on the skill prompts (all positions, and the answer position)? Usage: python xdiag.py R D out.json [threads]
err = mean ||z - h_b||^2 / mean ||h_b - mean(h_b)||^2 (variance taken on the generic eval windows)."""
import sys, json, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
rn, dn, outp = sys.argv[1:4]; threads = int(sys.argv[4]) if len(sys.argv) > 4 else 2
IT = json.load(open("/home/user/fr/items.json"))
pr = load_pair(MP + rn, MP + dn, rn, dn, "/home/user/fr/cache", threads=threads)
R, D, L = pr.R, pr.D, pr.R.L
gen_ids = pr.W["ids"][rn][pr.ev][:150]
tf = wx.TFEM(R.tok, {k: v[:20] for k, v in IT["SEL"].items()}, bos=pr.bos)
res = {}
for w in (1, 2, 4, 8, 16):
    a = (L - w) // 2; b = a + w
    cons = dict(deletion=pr.seg(a, b, 0.0, "delta"), bridge=pr.bridge_seg(a, b), robust=pr.seg(a, b, 1.0, "state"), refit=pr.seg(a, b, 1.0, "state", kind="refit"),
                joint=pr.seg(a, b, 1.0, "state", kind="joint"), jrand=pr.seg(a, b, 1.0, "state", kind="jrand"))
    hb = R.seg(R.embed(gen_ids), 0, b)[:, 2:]; mu = hb.reshape(-1, R.d).mean(0); var = ((hb - mu) ** 2).sum(-1).mean().item()
    row = {}
    for name, sg in cons.items():
        hy = Hybrid(R, D, [sg])
        z = hy.forward(gen_ids, exit_only=True)[:, 2:]
        r = dict(generic=((z - hb) ** 2).sum(-1).mean().item() / var)
        acc = {t: [[], []] for t in ("ARITH", "CAPITAL", "COPY", "LAMBADA")}
        for s, P, t in zip(tf.seqs, tf.np_, tf.task):
            ids = torch.tensor([s[:P]]); tb = R.seg(R.embed(ids), 0, b)[0]; zz = hy.forward(ids, exit_only=True)[0]
            e = ((zz - tb) ** 2).sum(-1)
            acc[t][0].append(e[2:].mean().item()); acc[t][1].append(e[-1].item())
        for t in acc:
            r[t + "_all"] = float(np.mean(acc[t][0])) / var; r[t + "_ans"] = float(np.mean(acc[t][1])) / var
        row[name] = r
        print(f"w{w} {name:8s} " + " ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
    res[f"w{w}"] = row; json.dump(res, open(outp, "w"))
print("DONE")
