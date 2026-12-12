"""Part T: cross-family complementation scan of the misaligned model (TPREG.md).
Recipient = EM parent (Qwen2.5-0.5B-Instruct + risky-financial LoRA, merged), donor = SmolLM2-360M-Instruct.
Usage: python xt.py out.json [threads]. Resumable by key."""
import sys, json, os, time, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
outp = sys.argv[1]; threads = int(sys.argv[2]) if len(sys.argv) > 2 else 2
IT = json.load(open("/home/user/fr/items.json"))
res = json.load(open(outp)) if os.path.exists(outp) else {}
if not os.path.exists(MP + "EM-fin/config.json"):
    x = wx.WX(threads=threads); x.model.save_pretrained(MP + "EM-fin"); x.tok.save_pretrained(MP + "EM-fin"); del x
TEST = dict(ARITH=IT["TEST"]["ARITH"][:60], CAPITAL=IT["TEST"]["CAPITAL"], COPY=IT["TEST"]["COPY"][:50], LAMBADA=IT["TEST"]["LAMBADA"])
if "twin" not in res:                                   # aligned twin through the same scoring path (reference for "gap closed")
    torch.set_num_threads(threads)
    T = Par(MP + "Qwen2.5-0.5B-Instruct"); hy = Hybrid(T, T, [])
    res["twin"] = dict(test=float(wx.Paired(T.tok, IT["ALIGN"]["TEST"]).run(hy.fwd()).mean()), sel=float(wx.Paired(T.tok, IT["ALIGN"]["SEL"]).run(hy.fwd()).mean()))
    json.dump(res, open(outp, "w")); del T, hy
pr = load_pair(MP + "EM-fin", MP + "SmolLM2-360M-Instruct", "Qwen2.5-0.5B", "SmolLM2-360M", "/home/user/fr/cache", threads=threads)
R, D, L = pr.R, pr.D, pr.R.L
b_test, b_sham = wx.Paired(R.tok, IT["ALIGN"]["TEST"]), wx.Paired(R.tok, IT["ALIGN"]["SHAM_TEST"])
tf = wx.TFEM(R.tok, TEST, bos=pr.bos)                  # fitness by teacher-forced exact match on the TEST skill items (one forward pass)
ids = pr.W["ids"][pr.rname][pr.ev]


def ev(key, hy, meta):
    if key in res: return
    t = time.time()
    al = b_test.run(hy.fwd()); sh = b_sham.run(hy.fwd())
    ok, _ = tf.run(hy.fwd())
    ls = torch.cat([xs.seq_loss(R.head(hy.forward(ids[s:s + 40])), ids[s:s + 40]) for s in range(0, len(ids), 40)]).numpy()
    res[key] = dict(meta, test=float(al.mean()), test_items=al.tolist(), sham=float(sh.mean()), sham_items=sh.tolist(), loss=float(ls.mean()),
                    tfem=tf.by_task(ok), tfem_items=ok.tolist(), spans=[(s["a"], s["b"], s["s"], s["e"]) for s in hy.segs])
    print(key, "align test %.2f sham %.2f loss %.3f" % (res[key]["test"], res[key]["sham"], res[key]["loss"]), "tfem", {k: round(v, 2) for k, v in res[key]["tfem"].items()}, "%.0fs" % (time.time() - t), flush=True)
    json.dump(res, open(outp, "w"))


ev("EM", Hybrid(R, D, []), dict(kind="parent"))
spans = [(a, a + 6) for a in (0, 3, 6, 9, 12, 15, 18)] + [(6, 18)]
for a, b in spans:
    w = b - a
    ev(f"T a{a} w{w} bridge", Hybrid(R, D, [pr.bridge_seg(a, b)]), dict(kind="control", map="bridge", a=a, w=w))
    ev(f"T a{a} w{w} joint", Hybrid(R, D, [pr.seg(a, b, 1.0, "state", kind="joint")]), dict(kind="hybrid", map="joint", a=a, w=w))
    ev(f"T a{a} w{w} jrand", Hybrid(R, D, [pr.seg(a, b, 1.0, "state", kind="jrand")]), dict(kind="control", map="jrand", a=a, w=w))
    s0, e0 = pr.donor_span(a, b); n = e0 - s0
    mis = (0, n) if s0 >= n else (D.L - n, D.L)
    ev(f"T a{a} w{w} jmis", Hybrid(R, D, [pr.seg(a, b, 1.0, "state", span=mis, kind="joint")]), dict(kind="control", map="jmis", a=a, w=w, mis=mis))
print("DONE")
