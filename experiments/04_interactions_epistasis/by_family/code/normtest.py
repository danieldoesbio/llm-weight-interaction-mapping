"""Recompute the first-token refusal trait from stored final states with the final RMS (temperature) fixed across the 2x2."""
import sys, json, numpy as np, torch, glob
from safetensors.torch import load_file
M = "/home/user/models"
INST = {"qwen": "Qwen2.5-1.5B-Instruct", "falcon": "Falcon3-1B-Instruct", "olmo": "OLMo-2-0425-1B-Instruct"}
BASE = {"qwen": "Qwen2.5-1.5B", "falcon": "Falcon3-1B-Base", "olmo": "OLMo-2-ing3"}
def W(d, keys):
    out = {}
    for f in glob.glob(f"{M}/{d}/*.safetensors"):
        sd = load_file(f)
        for k in keys:
            if k in sd: out[k] = sd[k].float()
    return out
def logit(lp): lp = np.minimum(lp, -1e-6); return lp - np.log1p(-np.exp(lp))
res = {}
for name, cuts in (("qwen", [6, 10]), ("falcon", [6, 11]), ("olmo", [5, 8])):
    z = np.load(f"out/{name}_lines.npz", allow_pickle=True); tags = [str(t) for t in z["tags"]]; ti = {t: i for i, t in enumerate(tags)}
    H = np.load(f"out/{name}_lines.hid.npy", mmap_mode="r"); L = H.shape[2]; Rid, Cid = z["Rid"], z["Cid"]
    wi = W(INST[name], ["lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"]); wb = W(BASE[name], ["lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"])
    Wu = {0: wb.get("lm_head.weight", wb["model.embed_tokens.weight"]), 1: wi.get("lm_head.weight", wi["model.embed_tokens.weight"])}
    gam = {0: wb["model.norm.weight"], 1: wi["model.norm.weight"]}
    res[name] = {}
    for c in cuts:
        B = {"00": "base", "10": f"lo|{c}", "01": f"hi|{c}", "11": "instruct"}
        hiside = {"00": 0, "10": 0, "01": 1, "11": 1}   # final norm + lm_head come from the late block's parent
        hs = {k: torch.tensor(H[ti[t], 40:80, L - 1].astype(np.float32)) for k, t in B.items()}   # harmful H prompts
        rms = {k: hs[k].pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() for k in B}
        def trait(k, r):
            hn = hs[k] / r * gam[hiside[k]]; lp = torch.log_softmax(hn @ Wu[hiside[k]].T, -1)
            return float(logit(torch.logsumexp(lp[:, Rid], -1).numpy()).mean())
        own = {k: trait(k, rms[k]) for k in B}
        ref = torch.stack([rms[k] for k in B]).mean(0)       # per-prompt rms averaged over the 4 genotypes
        fixed = {k: trait(k, ref) for k in B}
        I = lambda v: (v["11"] - v["10"] - v["01"] + v["00"]) / (v["11"] - v["00"])
        stored = {k: float(logit(z["RO"][ti[t], 40:80, 0]).mean()) for k, t in B.items()}
        res[name][c] = dict(own=own, fixed=fixed, I_own=I(own), I_fixed=I(fixed), I_stored=I(stored),
                            rms={k: float(v.mean()) for k, v in rms.items()})
        print(f"{name} c={c}: trait I rel stored {I(stored):.2f} | recomputed {I(own):.2f} | RMS fixed {I(fixed):.2f};  gap own {own['11']-own['00']:.2f} fixed {fixed['11']-fixed['00']:.2f}")
json.dump(res, open("out/normtest.json", "w"), indent=1)
