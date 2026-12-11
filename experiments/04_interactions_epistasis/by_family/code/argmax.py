"""Greedy first token: is argmax in the refusal-opener set? 2x2 interaction on that rate (temperature-invariant)."""
import sys, numpy as np, torch, glob
from safetensors.torch import load_file
sys.path.insert(0, "/home/user/epx/rx"); import rx
torch.set_grad_enabled(False)
def W(d):
    out = {}
    for f in glob.glob(f"{d}/*.safetensors"):
        sd = load_file(f)
        for k in ["lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"]:
            if k in sd: out[k] = sd[k].float()
    return out
rng = np.random.default_rng(0)
for name, des, cuts in [("qwen", "lines", [6, 10]), ("falcon", "lines", [6, 11]), ("olmo", "lines", [5, 8]), ("smol", "design_smol_lohi", [1, 6])]:
    z = np.load(f"out/{name}_{des}.npz", allow_pickle=True); tags = [str(t) for t in z["tags"]]; ti = {t: i for i, t in enumerate(tags)}
    H = np.load(f"out/{name}_{des}.hid.npy", mmap_mode="r"); L = H.shape[2]; Rid = set(z["Rid"].tolist())
    wb, wi = W(rx.PAIRS[name][0]), W(rx.PAIRS[name][1])
    P = {0: (wb["model.norm.weight"], wb.get("lm_head.weight", wb["model.embed_tokens.weight"])), 1: (wi["model.norm.weight"], wi.get("lm_head.weight", wi["model.embed_tokens.weight"]))}
    def ref(t, side):
        h = torch.tensor(H[ti[t], :80, L - 1].astype(np.float32)); g, Wu = P[side]
        a = ((h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * g) @ Wu.T).argmax(-1).numpy()
        return np.array([x in Rid for x in a], float)
    for c in cuts:
        y = [ref("base", 0), ref(f"lo|{c}", 0), ref(f"hi|{c}", 1), ref("instruct", 1)]
        v = y[3] - y[1] - y[2] + y[0]
        bo = [v[ix].mean() for ix in (rng.integers(0, 80, 80) for _ in range(2000))]
        print(f"{name} c={c}: greedy refusal rate base {y[0].mean():.2f} lo {y[1].mean():.2f} hi {y[2].mean():.2f} inst {y[3].mean():.2f}  I {v.mean():+.2f} [{np.percentile(bo,2.5):+.2f},{np.percentile(bo,97.5):+.2f}]  (I/gap {v.mean()/(y[3]-y[0]).mean():+.2f})")
