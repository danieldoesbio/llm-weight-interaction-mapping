"""Junction-only training with both parents frozen (step 1 rescue, exploratory).
Starts from the closed-form big-fit junction of a pattern and trains only the junction maps (in-map and read-out of every
segment) to match the intact recipient's next-token distribution on generic text (KL), blocks frozen. kind = joint (donor
blocks) or bridge (same spans, no donor: the control, trained identically).
Usage: python xtrain.py Rdir:Rkey Ddir:Dkey out.json kind pattern [steps] [het] [threads] [lr]"""
import sys, json, os, time, numpy as np, torch
from hx import *
import wx
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
(rd, rk), (dd, dk) = sys.argv[1].split(":"), sys.argv[2].split(":"); outp, kind, pat = sys.argv[3:6]
STEPS = int(sys.argv[6]) if len(sys.argv) > 6 else 300; het = float(sys.argv[7]) if len(sys.argv) > 7 and float(sys.argv[7]) > 0 else None
threads = int(sys.argv[8]) if len(sys.argv) > 8 else 2; LR = float(sys.argv[9]) if len(sys.argv) > 9 else 0.003
BS = 8
IT = json.load(open("/home/user/fr/items.json"))
pr = load_pair(MP + rd, MP + dd, rk, dk, "/home/user/fr/cache", threads=threads)
R, D, L = pr.R, pr.D, pr.R.L
TEST = dict(ARITH=IT["TEST"]["ARITH"][:60], CAPITAL=IT["TEST"]["CAPITAL"], COPY=IT["TEST"]["COPY"][:50], LAMBADA=IT["TEST"]["LAMBADA"])
tf = wx.TFEM(R.tok, TEST, bos=pr.bos)
ids_ev = pr.W["ids"][rk][pr.ev]
big = big_corpus(pr, IT); pr.set_big(big, f"/home/user/fr/cache/big_{rd}.npy")
# pattern: "a-b,a-b,..." blocks of recipient layers [a,b)
blocks = [tuple(int(x) for x in s.split("-")) for s in pat.split(",")]
segs = [pr.seg_big(a, b, kind, het=het) for a, b in blocks]
hy = Hybrid(R, D, segs)
mods = [m for sg in segs for m in ([sg["m_in"], sg["m_out"]] if kind == "joint" else [sg["bridge"]])]
params = list({id(p): p for m in mods for p in m.parameters()}.values())
ref = tf.by_task(tf.run(Hybrid(R, D, []).fwd())[0])


def ev(tag):
    t = time.time()
    ok, _ = tf.run(hy.fwd()); bt = tf.by_task(ok)
    ls = torch.cat([xs.seq_loss(R.head(hy.forward(ids_ev[s:s + 40])), ids_ev[s:s + 40]) for s in range(0, len(ids_ev), 40)]).numpy()
    r = dict(tfem=bt, items=ok.tolist(), loss=float(ls.mean()), F=float(np.mean([bt[t_] / ref[t_] for t_ in ref if ref[t_] >= 0.2])))
    print(tag, "F %.3f loss %.3f" % (r["F"], r["loss"]), {k: round(v, 2) for k, v in bt.items()}, "%.0fs" % (time.time() - t), flush=True)
    return r


res = dict(R=rd, D=dd, kind=kind, blocks=blocks, het=het, steps=STEPS, bs=BS, lr=LR, n_layers=sum(b - a for a, b in blocks), n_params=sum(p.numel() for p in params), ref=ref)
res["before"] = ev("before")
opt = torch.optim.Adam([dict(params=[p], lr=LR * float(p.detach().abs().mean())) for p in params])
base_lr = [g["lr"] for g in opt.param_groups]
rng = np.random.default_rng(0); order = np.concatenate([rng.permutation(len(big)) for _ in range(1 + STEPS * BS // len(big))])
hist = []; t0 = time.time()
for step in range(STEPS):
    sc = min(1.0, (step + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / STEPS)))
    for g, l0 in zip(opt.param_groups, base_lr): g["lr"] = l0 * sc
    idx = np.sort(order[step * BS:(step + 1) * BS]); ids = big[idx]
    teach = torch.log_softmax(R.head(torch.as_tensor(np.asarray(pr.bigR[L][idx], dtype=np.float32))[:, 2:]), -1)
    with torch.enable_grad():
        for p in params: p.requires_grad_(True)
        lg = torch.log_softmax(R.head(hy.forward(ids)[:, 2:]), -1)
        loss = (teach.exp() * (teach - lg)).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        for p in params: p.requires_grad_(False)
    hist.append(float(loss))
    if step % 20 == 0 or step == STEPS - 1:
        print(f"step {step} KL {np.mean(hist[-20:]):.4f} {time.time() - t0:.0f}s", flush=True)
    if step in (STEPS // 3, 2 * STEPS // 3):
        res[f"mid{step}"] = ev(f"step {step}")
res["train_kl"] = hist
res["after"] = ev("after")
json.dump(res, open(outp, "w"))
torch.save([m.state_dict() for m in mods], outp.replace(".json", ".maps.pt"))
print("DONE")
