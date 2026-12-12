"""X4 junction repair. Train only the in/out maps of a hybrid (blocks frozen) on generic text; control = same span deleted
and bypassed by a trainable linear bridge (ridge init), same data, steps and optimiser.
Usage: python xrepair.py R D a b arm out.json [threads] [steps]     arm = hybrid | bridge"""
import sys, json, os, time, re, random, numpy as np, torch
from hx import *
import wx
MP = "/home/user/fr/models/"
rn, dn, a, b, arm, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
threads = int(sys.argv[7]) if len(sys.argv) > 7 else 4; STEPS = int(sys.argv[8]) if len(sys.argv) > 8 else 150
BS, T, LR = 6, 48, 0.003
IT = json.load(open("/home/user/fr/items.json"))
torch.set_grad_enabled(False)
pr = load_pair(MP + rn, MP + dn, rn, dn, "/home/user/fr/cache", threads=threads)
R, D, L = pr.R, pr.D, pr.R.L
TEST = dict(ARITH=IT["TEST"]["ARITH"][:60], CAPITAL=IT["TEST"]["CAPITAL"], COPY=IT["TEST"]["COPY"][:50], LAMBADA=IT["TEST"]["LAMBADA"])
ids_ev = pr.W["ids"][rn][pr.ev]; reg = np.array(pr.W["register"])[pr.ev]
tf = wx.TFEM(R.tok, IT["SEL"], bos=pr.bos)
# ---- generic training text: fit halves of the probe files, no digits, no capital / country names
ban = set()
for it in IT["TEST"]["CAPITAL"] + IT["SEL"]["CAPITAL"]:
    ban.add(it["answer"].lower()); ban.add(it["prompt"].split("The capital of ")[-1][:-3].replace("the ", "").lower())
ban |= {"france", "paris", "japan", "tokyo", "italy", "rome"}
stories = [" ".join(s.split()) for s in open("/mnt/project-files/models/probe.txt").read().split("<|endoftext|>") if len(s.split()) > 30]
wiki = [" ".join(l.split()) for l in open("/mnt/project-files/models/probe_wikitext.txt") if len(l.split()) > 40 and not l.strip().startswith("=")]
random.Random(0).shuffle(stories); random.Random(1).shuffle(wiki)
def clean(pool, n):
    out = []
    for s in pool:
        lo = s.lower()
        if re.search(r"\d", s) or any(w in lo for w in ban): continue
        e = R.tok(" " + s, add_special_tokens=False)["input_ids"]
        if len(e) >= T - 1: out.append([pr.bos] + e[:T - 1])
        if len(out) == n: break
    return out
need = STEPS * BS // 2 + BS
train = clean(stories[:len(stories) // 2], need) + clean(wiki[:len(wiki) // 2], need)
random.Random(5).shuffle(train); train = torch.tensor(train)
print("train windows", len(train), flush=True)
sg = pr.seg(a, b, 1.0, "state") if arm == "hybrid" else pr.bridge_seg(a, b)
hy = Hybrid(R, D, [sg])
mods = [sg["m_in"], sg["m_out"]] if arm == "hybrid" else [sg["bridge"]]
params = [p for m in mods for p in m.parameters()]


def ev(tag):
    t = time.time()
    ls = torch.cat([xs.seq_loss(R.head(hy.forward(ids_ev[s:s + 40])), ids_ev[s:s + 40]) for s in range(0, len(ids_ev), 40)]).numpy()
    ok, _ = tf.run(hy.fwd())
    g = gen_fitness_h(hy, R.tok, TEST, pr.bos, wx.score, n_lambada=80)
    r = dict(loss_ts=float(ls[reg == "ts"].mean()), loss_wk=float(ls[reg == "wk"].mean()), tfem=tf.by_task(ok), gen={k: float(np.mean(v)) for k, v in g.items()}, gen_items=g)
    print(tag, "loss ts %.3f wk %.3f" % (r["loss_ts"], r["loss_wk"]), "gen", {k: round(v, 2) for k, v in r["gen"].items()}, "tfem", {k: round(v, 2) for k, v in r["tfem"].items()}, "%.0fs" % (time.time() - t), flush=True)
    return r


res = dict(R=rn, D=dn, a=a, b=b, arm=arm, steps=STEPS, bs=BS, T=T, lr=LR, n_params=sum(p.numel() for p in params), span=(sg["s"], sg["e"]))
res["before"] = ev("before")
opt = torch.optim.Adam([dict(params=[p], lr=LR * float(p.detach().abs().mean())) for p in params])
base_lr = [g["lr"] for g in opt.param_groups]
hist = []; t0 = time.time()
for step in range(STEPS):
    sc = min(1.0, (step + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / STEPS)))
    for g, l0 in zip(opt.param_groups, base_lr): g["lr"] = l0 * sc
    ids = train[step * BS:(step + 1) * BS]
    with torch.enable_grad():
        for p in params: p.requires_grad_(True)
        lg = R.head(hy.forward(ids))
        loss = torch.nn.functional.cross_entropy(lg[:, 2:-1].reshape(-1, lg.shape[-1]), ids[:, 3:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        for p in params: p.requires_grad_(False)
    hist.append(float(loss))
    if step % 10 == 0 or step == STEPS - 1:
        print(f"step {step} loss {np.mean(hist[-10:]):.3f} {time.time()-t0:.0f}s", flush=True)
res["train_loss"] = hist
res["after"] = ev("after")
json.dump(res, open(outp, "w"))
torch.save([m.state_dict() for m in mods], outp.replace(".json", ".maps.pt"))
print("DONE")
