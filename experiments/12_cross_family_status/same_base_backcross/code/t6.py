import numpy as np, torch, sys
from hx import *
torch.set_grad_enabled(False)
MP = "/home/user/fr/models/"
for r, d in [("SmolLM2-360M", "Qwen2.5-0.5B"), ("pythia-160m", "pythia-160m-seed1")]:
    pr = load_pair(MP + r, MP + d, r, d, "/home/user/fr/cache", threads=1)
    S = pr.cka; np.save(f"/home/user/fr/out/cka_{r}.npy", S)
    print(r, d, "argmax donor layer per recipient boundary:", S.argmax(1).tolist())
    for a in range(0, S.shape[0], max(1, S.shape[0] // 8)):
        print(a, np.round(S[a, ::max(1, S.shape[1] // 12)], 2).tolist())
    # held-out R2 of a ridge map at proportional vs path layers for two boundaries
