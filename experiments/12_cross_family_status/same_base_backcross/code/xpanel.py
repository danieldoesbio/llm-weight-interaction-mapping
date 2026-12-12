"""Panel-ready junctions (step 1, exploratory): one junction per block, all blocks' junctions trained TOGETHER under random donor
patterns, both parents frozen. Every step draws a random set of donor blocks, builds that hybrid and matches the intact recipient's
next-token distribution on generic text (KL). kind = joint (donor blocks), bridge (same spans, no donor: the no-donor control,
trained identically with the same pattern stream) or jrand (no donor; in-map -> fixed random gelu features -> read-out, the same
trainable parameters as joint: the capacity control) or serial (in-map -> donor block -> out-map with no entry skip: all information passes through the donor block).
Usage: python xpanel.py Rdir:Rkey Ddir:Dkey out.json kind w lo hi [steps=400 threads=2 lr=0.003 evals=all,altA fmt=0.25 mode=rand|all]
fmt = share of each batch drawn from task-format text (hx.format_corpus: held-out operands and words, no evaluation item)."""
import sys, json, os, time, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
(rd, rk), (dd, dk) = sys.argv[1].split(":"), sys.argv[2].split(":"); outp, kind = sys.argv[3:5]; w, lo, hi = (int(x) for x in sys.argv[5:8])
KW = dict(a.split("=") for a in sys.argv[8:])
STEPS = int(KW.get("steps", 400)); threads = int(KW.get("threads", 2)); LR = float(KW.get("lr", 0.003)); EV = KW.get("evals", "all,altA,altB,centre").split(",")
FMT = float(KW.get("fmt", 0)); MODE = KW.get("mode", "rand"); BS = 8; NF = int(round(FMT * BS))     # NF task-format sequences per batch of 8
IT = json.load(open("/home/user/fr/items.json"))
pr = load_pair(MP + rd, MP + dd, rk, dk, "/home/user/fr/cache", threads=threads)
R, D, L = pr.R, pr.D, pr.R.L
TEST = dict(ARITH=IT["TEST"]["ARITH"][:60], CAPITAL=IT["TEST"]["CAPITAL"], COPY=IT["TEST"]["COPY"][:50], LAMBADA=IT["TEST"]["LAMBADA"])
tf = wx.TFEM(R.tok, TEST, bos=pr.bos)
ids_ev = pr.W["ids"][rk][pr.ev]
big = big_corpus(pr, IT); pr.set_big(big, f"/home/user/fr/cache/big_{rd}.npy")
if NF:
    fmt_ids = format_corpus(pr, IT); t = time.time()
    fmt_T = torch.cat([Hybrid(R, D, []).forward(fmt_ids[s:s + 40]).half() for s in range(0, len(fmt_ids), 40)])   # intact recipient final states
    print("format corpus", tuple(fmt_ids.shape), "%.0fs" % (time.time() - t), flush=True)
blocks = [(a, a + w) for a in range(lo, hi, w)]; K = len(blocks)
ck = outp.replace(".json", ".ck.pt")
def serial_seg(a, b):
    """serial junction: recipient state -> in-map -> donor block -> out-map; NO entry skip, everything passes through the donor block."""
    s_, e_ = pr.donor_span(a, b); bos, first = pr.sinks(s_)
    return dict(a=a, b=b, s=s_, e=e_, alpha=1.0, mode="state", m_in=pr.m_in(a, s_, "ridge"), m_out=pr.m_refit(a, b, s_, e_), bosD=bos, firstD=first)


t = time.time(); segs = [serial_seg(a, b) if kind == "serial" else pr.seg_big(a, b, kind) for a, b in blocks]; print("closed-form init %.0fs" % (time.time() - t), flush=True)
mods = [m for sg in segs for m in ([sg["m_in"], sg["m_out"]] if kind in ("joint", "jrand", "serial") else [sg["bridge"]])]
params = list({id(p): p for m in mods for p in m.parameters()}.values())
res = json.load(open(outp)) if os.path.exists(outp) else dict(R=rd, D=dd, kind=kind, blocks=blocks, steps=STEPS, bs=BS, lr=LR, fmt=FMT, mode=MODE, n_params=sum(p.numel() for p in params), evals={}, train_kl=[])
step0 = 0
if os.path.exists(ck):
    c = torch.load(ck); step0 = c["step"]
    for m, sd in zip(mods, c["maps"]): m.load_state_dict(sd)
    print("resumed at step", step0, flush=True)
if "ref" not in res: res["ref"] = tf.by_task(tf.run(Hybrid(R, D, []).fwd())[0])
ref = res["ref"]
PAT = {"all": list(range(K)), "altA": list(range(0, K, 2)), "altB": list(range(1, K, 2)), "centre": list(range(K // 4, K // 4 + (K + 1) // 2)),
       "q1": [1, K - 2] if K >= 4 else [0], "one": [K // 2]}


def ev(tag, g):
    key = f"{tag}|{'.'.join(map(str, g))}"
    if key in res["evals"]: return
    t = time.time(); hy = Hybrid(R, D, [segs[k] for k in g])
    ok, _ = tf.run(hy.fwd()); bt = tf.by_task(ok)
    ls = torch.cat([xs.seq_loss(R.head(hy.forward(ids_ev[s:s + 40])), ids_ev[s:s + 40]) for s in range(0, len(ids_ev), 40)]).numpy()
    r = dict(g=g, n_layers=len(g) * w, share=len(g) * w / L, tfem=bt, items=ok.tolist(), loss=float(ls.mean()), F=float(np.mean([bt[t_] / ref[t_] for t_ in ref if ref[t_] >= 0.2])))
    res["evals"][key] = r; json.dump(res, open(outp, "w"))
    print(f"{key:30s} share {r['share']:.2f} F {r['F']:.3f} loss {r['loss']:.3f}", {k: round(v, 2) for k, v in bt.items()}, "%.0fs" % (time.time() - t), flush=True)


if step0 == 0:
    for nm in EV[:2]: ev("before " + nm, PAT[nm])
opt = torch.optim.Adam([dict(params=[p], lr=LR * float(p.detach().abs().mean())) for p in params])
base_lr = [g["lr"] for g in opt.param_groups]
rng = np.random.default_rng(0); order = np.concatenate([rng.permutation(len(big)) for _ in range(1 + STEPS * BS // len(big))])
grng = np.random.default_rng(1); genos = [sorted(grng.choice(K, size=int(grng.integers(1, K + 1)), replace=False).tolist()) for _ in range(STEPS)]
if MODE == "all": genos = [list(range(K))] * STEPS
frng = np.random.default_rng(2); forder = np.concatenate([frng.permutation(600) for _ in range(2 + STEPS * max(NF, 1) // 600)]) if NF else None
hist = res["train_kl"][:step0]; t0 = time.time()
for step in range(step0, STEPS):
    sc = min(1.0, (step + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / STEPS)))
    for g_, l0 in zip(opt.param_groups, base_lr): g_["lr"] = l0 * sc
    idx = np.sort(order[step * BS:(step + 1) * BS])[:BS - NF]; ids = big[idx]
    hT = torch.as_tensor(np.asarray(pr.bigR[L][idx], dtype=np.float32))
    if NF:
        fi = forder[step * NF:(step + 1) * NF]; ids = torch.cat([ids, fmt_ids[fi]]); hT = torch.cat([hT, fmt_T[fi].float()])
    teach = torch.log_softmax(R.head(hT[:, 2:]), -1)
    hy = Hybrid(R, D, [segs[k] for k in genos[step]])
    with torch.enable_grad():
        for p in params: p.requires_grad_(True)
        lg = torch.log_softmax(R.head(hy.forward(ids)[:, 2:]), -1)
        loss = (teach.exp() * (teach - lg)).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        for p in params: p.requires_grad_(False)
    hist.append(float(loss))
    if step % 20 == 0 or step == STEPS - 1:
        print(f"step {step} KL {np.mean(hist[-20:]):.4f} {time.time() - t0:.0f}s", flush=True)
    if (step + 1) % 50 == 0 or step == STEPS - 1:
        torch.save(dict(step=step + 1, maps=[m.state_dict() for m in mods]), ck); res["train_kl"] = hist; json.dump(res, open(outp, "w"))
for nm in EV: ev("after " + nm, PAT[nm])
print("DONE")
