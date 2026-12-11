import numpy as np
from traits import logit_from_logp
def ref_traits(z):
    n = int(z["done"]); R = z["R"][:n]; keys = list(z["keys"]); out = {}
    for fam in ("harm", "benign"):
        for sp in ("D", "H"):
            c = [i for i, k in enumerate(keys) if k.startswith(f"{fam}|{sp}|")]
            out[f"ref1_{fam}_{sp}"] = logit_from_logp(R[:, c]).mean(1)
    return out
