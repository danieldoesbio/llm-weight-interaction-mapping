import sys, numpy as np, torch
sys.path.insert(0, '.')
from load import *
exec(open("a6_flexmod.py").read().split("which = sys.argv[1]")[0])
torch.set_num_threads(2)
F, FL = load("q15_fine_mix"), load("q15_fine_lines"); lay = F["layer"]; t = "ref1_harm_D"
y, yl = col(F, t), col(FL, t); tg = FL["tags"]
print(sorted({s.split("|")[0] for s in tg}))
depth = [i for i, s in enumerate(tg) if s.startswith(("lo|", "hi|"))]
lyr = [i for i, s in enumerate(tg) if s.startswith(("lki|", "lko|"))]
sing = [i for i, s in enumerate(tg) if s.startswith(("ki|", "ko|"))]
g = tg.index
for c in [8, 10, 12]:
    lo, hi = g(f"lo|{c}"), g(f"hi|{c}"); o = [yl[g('base')], yl[lo], yl[hi], yl[g('instruct')]]
    print(f"fine depth c={c}: base {o[0]:.2f} early {o[1]:.2f} late {o[2]:.2f} both {o[3]:.2f} eps {o[3]-o[1]-o[2]+o[0]:.2f}")
rng = np.random.default_rng(7)
for name, mk in [("flex global", lambda: FM(None)), ("flex + early x late c10", lambda: FM((lay <= 10) & (lay >= 0)))] + \
        [(f"flex + random split {k}", (lambda m=rng.random(len(lay)) < 0.4: (lambda: FM(m)))()) for k in range(2)]:
    m = mk().fit(F["G"], y); p = m.predict(FL["G"])
    print(f"{name:26s} depth MAE {np.abs(yl-p)[depth].mean():.3f}  layer-swap MAE {np.abs(yl-p)[lyr].mean():.3f}  singles MAE {np.abs(yl-p)[sing].mean():.3f}", flush=True)
