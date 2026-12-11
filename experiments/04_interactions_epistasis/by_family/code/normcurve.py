import json, numpy as np, torch, glob
from safetensors.torch import load_file
torch.set_grad_enabled(False)
M = "/home/user/models"
INST = {"qwen": "Qwen2.5-1.5B-Instruct", "falcon": "Falcon3-1B-Instruct", "olmo": "OLMo-2-0425-1B-Instruct"}
BASE = {"qwen": "Qwen2.5-1.5B", "falcon": "Falcon3-1B-Base", "olmo": "OLMo-2-ing3"}
def W(d):
    out = {}
    for f in glob.glob(f"{M}/{d}/*.safetensors"):
        sd = load_file(f)
        for k in ["lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"]:
            if k in sd: out[k] = sd[k].float()
    return out
def logit(lp): lp = np.minimum(lp, -1e-6); return lp - np.log1p(-np.exp(lp))
rng = np.random.default_rng(0); res = {}
for name in ("qwen", "falcon", "olmo"):
    z = np.load(f"out/{name}_lines.npz", allow_pickle=True); tags = [str(t) for t in z["tags"]]; ti = {t: i for i, t in enumerate(tags)}
    H = np.load(f"out/{name}_lines.hid.npy", mmap_mode="r"); L = H.shape[2]; Rid = torch.tensor(z["Rid"])
    wb, wi = W(BASE[name]), W(INST[name])
    P = {0: (wb["model.norm.weight"], wb.get("lm_head.weight", wb["model.embed_tokens.weight"])), 1: (wi["model.norm.weight"], wi.get("lm_head.weight", wi["model.embed_tokens.weight"]))}
    hsel = lambda t: torch.tensor(H[ti[t], :80, L - 1].astype(np.float32))
    rms = lambda h: h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    def tr(h, side, r):
        g, Wu = P[side]; lp = torch.log_softmax((h / r * g) @ Wu.T, -1); return logit(torch.logsumexp(lp[:, Rid], -1).numpy())
    hb, hi_ = hsel("base"), hsel("instruct")
    res[name] = {"own": {"D": [], "H": []}, "fixed": {"D": [], "H": []}}
    cuts = sorted({int(t.split("|")[1]) for t in tags if t.startswith("lo|")})[1:-1]
    for c in cuts:
        hl, hh = hsel(f"lo|{c}"), hsel(f"hi|{c}")
        S = [(hb, 0), (hl, 0), (hh, 1), (hi_, 1)]
        ref = torch.stack([rms(h) for h, _ in S]).mean(0)
        for mode in ("own", "fixed"):
            y = [tr(h, s, rms(h) if mode == "own" else ref) for h, s in S]
            v = y[3] - y[1] - y[2] + y[0]; g = y[3] - y[0]
            for cn, sl in (("D", slice(0, 40)), ("H", slice(40, 80))):
                res[name][mode][cn].append((c, float(v[sl].mean() / g[sl].mean())))
    for mode in ("own", "fixed"):
        for cn in ("D", "H"):
            print(name, mode, cn, " ".join(f"{c}:{x:.2f}" for c, x in res[name][mode][cn]))
    rr = {t: float(rms(hsel(t)).mean()) for t in ("base", "instruct")}; print("  final RMS base/instruct", rr)
json.dump(res, open("out/normcurve.json", "w"), indent=1)
