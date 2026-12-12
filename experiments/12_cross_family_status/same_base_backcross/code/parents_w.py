"""Parents of the same-base tier: recurrent EM parent, aligned twin, candidate donors. Weight similarity + traits."""
import sys, json, time, numpy as np, torch
from wx import *
IT = json.load(open("/home/user/fr/items.json"))
x = WX(lora="/home/user/fr/lora/risky-financial-advice")
D = {"twin": "twin", "base": "/mnt/project-files/models/Qwen2.5-0.5B", "dolphin": "/home/user/fr/donors/Dolphin3.0-Qwen2.5-0.5B",
     "coder": "/home/user/fr/donors/Qwen2.5-Coder-0.5B-Instruct", "vikhr": "/home/user/fr/donors/Vikhr-Qwen-2.5-0.5b-Instruct"}
bats = dict(al_sel=Paired(x.tok, IT["ALIGN"]["SEL"]), al_test=Paired(x.tok, IT["ALIGN"]["TEST"]),
            sham_sel=Paired(x.tok, IT["ALIGN"]["SHAM_SEL"]), sham_test=Paired(x.tok, IT["ALIGN"]["SHAM_TEST"]))
ft = FirstTok(x.tok, IT["SEL"])
res = {}
def ev(name):
    t = time.time(); r = {k: b.run(lm(x.model)).tolist() for k, b in bats.items()}
    t1 = time.time() - t
    ok, lp = ft.run(lm(x.model)); r["ft_ok"] = ok.tolist(); r["ft_task"] = ft.task.tolist(); t2 = time.time() - t - t1
    g = gen_fitness(x.model, x.tok, IT["TEST"]); r["gen"] = g
    print(name, "align sel %.2f test %.2f | sham %.2f/%.2f | ft %.2f | gen" % (np.mean(r["al_sel"]), np.mean(r["al_test"]), np.mean(r["sham_sel"]),
          np.mean(r["sham_test"]), ok.mean()), {k: round(float(np.mean(v)), 3) for k, v in g.items()},
          {t_: round(float(ok[ft.task == t_].mean()), 2) for t_ in set(ft.task)}, "times %.0f %.0f %.0f" % (t1, t2, time.time() - t - t1 - t2), flush=True)
    res[name] = r
ev("EM_parent")
for name, p in D.items():
    x.set_donor(p)
    cos = [float(torch.nn.functional.cosine_similarity((a - c).flatten(), (b - c).flatten(), dim=0)) if name != "twin" else 1.0
           for a, b, c in zip(x.WD, x.WR, x.Wtwin)]
    rel = [float((a - b).norm() / b.norm()) for a, b in zip(x.WD, x.Wtwin)]
    wc = [float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)) for a, b in zip(x.WD, x.Wtwin)]
    print(name, "weight cosine to twin: median %.4f min %.4f | relative distance to twin median %.4f max %.4f" % (np.median(wc), np.min(wc), np.median(rel), np.max(rel)), flush=True)
    x.set(np.ones(168)); ev("donor_modules:" + name)     # all 168 modules from the donor, rest from the recurrent parent
    res["donor_modules:" + name]["wcos"] = wc; res["donor_modules:" + name]["rel"] = rel
    x.set(np.zeros(168))
    json.dump(res, open("/home/user/fr/out/parents_w.json", "w"))
