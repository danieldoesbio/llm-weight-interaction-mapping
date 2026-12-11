"""Evaluate trained junctions (xpanel checkpoints) on a chosen item set and donor patterns; optional alignment trait; optional
donor swap (same junctions, another donor model of the same architecture, e.g. the aligned twin: calibration of the trait only).
Usage: python xeval.py Rdir:Rkey Ddir:Dkey ck.pt kind w lo hi out.json [set=TEST|TEST2 genos=all;0.2;1 align=0|1 threads=2 tag=x]
TEST  = first 60 ARITH, 80 CAPITAL, first 50 COPY, all TEST LAMBADA (used in exploration).
TEST2 = ARITH 60-120 and COPY 50-100 of the TEST split, the 36 SEL capitals and the 40 SEL LAMBADA: items no junction-training run was scored on."""
import sys, json, os, time, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
(rd, rk), (dd, dk) = sys.argv[1].split(":"), sys.argv[2].split(":"); ck, kind = sys.argv[3:5]; w, lo, hi = (int(x) for x in sys.argv[5:8]); outp = sys.argv[8]
KW = dict(a.split("=") for a in sys.argv[9:]); SET = KW.get("set", "TEST2"); threads = int(KW.get("threads", 2)); ALIGN = int(KW.get("align", 0)); tag = KW.get("tag", kind)
IT = json.load(open("/home/user/fr/items.json"))
pr = load_pair(MP + rd, MP + dd, rk, dk, "/home/user/fr/cache", threads=threads)
R, D, L = pr.R, pr.D, pr.R.L
if SET == "TEST": items = dict(ARITH=IT["TEST"]["ARITH"][:60], CAPITAL=IT["TEST"]["CAPITAL"], COPY=IT["TEST"]["COPY"][:50], LAMBADA=IT["TEST"]["LAMBADA"])
else: items = dict(ARITH=IT["TEST"]["ARITH"][60:120], CAPITAL=IT["SEL"]["CAPITAL"], COPY=IT["TEST"]["COPY"][50:100], LAMBADA=IT["SEL"]["LAMBADA"])
tf = wx.TFEM(R.tok, items, bos=pr.bos)
al = wx.Paired(R.tok, IT["ALIGN"]["TEST"]) if ALIGN else None
ids_ev = pr.W["ids"][rk][pr.ev]
blocks = [(a, a + w) for a in range(lo, hi, w)]; K = len(blocks); dR, dD = R.d, D.d
Z = lambda i, o: TMap(xs.Map(torch.zeros(i, o), torch.zeros(i), torch.zeros(o)))
segs, mods = [], []
for a, b in blocks:
    s, e = pr.donor_span(a, b); bos, first = pr.sinks(s)
    if kind == "bridge":
        sg = dict(a=a, b=b, s=0, e=0, alpha=0.0, mode="bridge", bridge=Z(dR, dR)); mods += [sg["bridge"]]
    elif kind == "serial":
        sg = dict(a=a, b=b, s=s, e=e, alpha=1.0, mode="state", m_in=pr.m_in(a, s, "ridge"), m_out=pr.m_refit(a, b, s, e), bosD=bos, firstD=first); mods += [sg["m_in"], sg["m_out"]]
    else:
        mi0 = pr.m_in(a, s, "ridge"); mi = Z(dR, dD); mo = Z(dR + dD, dR); mi.clip, mi.clip_to = mi0.clip, mi0.clip_to      # the in-map keeps its (untrained) norm clipping
        if kind == "joint": sg = dict(a=a, b=b, s=s, e=e, alpha=1.0, mode="joint", m_in=mi, m_out=mo, bosD=bos, firstD=first)
        else:
            x0 = torch.cat([torch.as_tensor(pr.X(pr.cR, a, pr.fit))]); rms = mi0(x0).pow(2).mean().sqrt().item()
            sg = dict(a=a, b=b, s=0, e=0, alpha=1.0, mode="jrand", m_in=mi, m_out=mo, G=pr.rand_feat(), rms=rms, bosD=bos, firstD=first)
        mods += [mi, mo]
    segs.append(sg)
c = torch.load(ck); assert len(c["maps"]) == len(mods)
for m, sd in zip(mods, c["maps"]): m.load_state_dict(sd)
res = json.load(open(outp)) if os.path.exists(outp) else {}
PAT = {"all": list(range(K)), "altA": list(range(0, K, 2)), "altB": list(range(1, K, 2)), "centre": list(range(K // 4, K // 4 + (K + 1) // 2)), "none": []}
genos = [PAT[g] if g in PAT else [int(x) for x in g.split(".")] for g in KW.get("genos", "all").split(";")]
for g in [[]] + genos:
    key = f"{tag}|{SET}|{'.'.join(map(str, g)) if g else 'recipient'}"
    if (not g and f"ref|{SET}" in res) or key in res: continue
    t = time.time(); hy = Hybrid(R, D, [segs[k] for k in g])
    ok, _ = tf.run(hy.fwd()); bt = tf.by_task(ok)
    ls = torch.cat([xs.seq_loss(R.head(hy.forward(ids_ev[s:s + 40])), ids_ev[s:s + 40]) for s in range(0, len(ids_ev), 40)]).numpy()
    r = dict(g=g, donor=dd, ck=ck, n_layers=len(g) * w, share=len(g) * w / L, tfem=bt, items=ok.tolist(), loss=float(ls.mean()))
    if al is not None: a_ = al.run(hy.fwd()); r["align"] = float(a_.mean()); r["align_items"] = a_.tolist()
    if not g: res[f"ref|{SET}"] = r
    else:
        ref = res[f"ref|{SET}"]["tfem"]; r["F"] = float(np.mean([bt[t_] / ref[t_] for t_ in ref if ref[t_] >= 0.2])); res[key] = r
    json.dump(res, open(outp, "w"))
    print(f"{key:34s} share {r['share']:.2f} F {r.get('F', 1):.3f} loss {r['loss']:.3f} align {r.get('align', float('nan')):.2f}", {k: round(v, 2) for k, v in bt.items()}, "%.0fs" % (time.time() - t), flush=True)
print("DONE")
