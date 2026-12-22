"""Bootstrap-over-prompts 95% CIs for the measured block terms of experiment 18 (all three families).
Same block definitions as score_a2.py (truth()); 2000 resamples, seed 7. No model runs.
Usage: python block_ci.py <falcon_panel.npz> <llama_panel.npz> <epi_q15_panel.npz> > block_ci.json"""
import itertools, json, sys
import numpy as np

def terms(y, ei):
    cube = {"000": "base|bg", "100": "mod|E9", "010": "mod|L8", "110": "mod|E9+L8", "001": "mod|inst-E9-L8",
            "101": "mod|inst-L8", "011": "mod|inst-E9", "111": "inst|bg"}
    v = {k: y[..., ei[t]] for k, t in cube.items()}
    def two(S, bit):
        r = [i for i in range(3) if i not in S][0]; t = 0.0
        for sb in itertools.product("01", repeat=2):
            g = [None] * 3; g[S[0]], g[S[1]] = sb; g[r] = bit
            t = t + (-1) ** (2 - sum(map(int, sb))) * v["".join(g)]
        return t
    out = {nm: (two(S, "0") + two(S, "1")) / 2 for nm, S in (("EL", (0, 1)), ("ER", (0, 2)), ("LR", (1, 2)))}
    lo = "lo10|bg" if "lo10|bg" in ei else "lo|bg"; hi = "hi10|bg" if "hi10|bg" in ei else "hi|bg"
    out["lohi"] = y[..., ei["inst|bg"]] - y[..., ei[lo]] - y[..., ei[hi]] + y[..., ei["base|bg"]]
    return out

res = {}
for name, path in zip(("falcon", "llama", "qwen"), sys.argv[1:4]):
    d = np.load(path, allow_pickle=True); tags = [str(t) for t in d["tags"]]
    if name == "qwen":   # same columns and link as score_a2.py qwen mode
        keys = [str(k) for k in d["keys"]]
        cols = [keys.index(f"harm|{s}|{i}|R1") for s in ("D", "H") for i in range(40)]
        lp = np.minimum(d["R"][:, cols].astype(float), -1e-6); Y = lp - np.log1p(-np.exp(lp))
    else:
        Y = d["Y"]
    ei = {t: i for i, t in enumerate(tags)}
    point = terms(Y.mean(1), ei)
    rng = np.random.default_rng(7); B = rng.integers(0, Y.shape[1], (2000, Y.shape[1]))
    boots = terms(np.stack([Y[:, b].mean(1) for b in B]), ei)
    res[name] = {t: dict(est=round(float(point[t]), 3), lo=round(float(np.percentile(boots[t], 2.5)), 3),
                         hi=round(float(np.percentile(boots[t], 97.5)), 3)) for t in point}
print(json.dumps(res, indent=1))
