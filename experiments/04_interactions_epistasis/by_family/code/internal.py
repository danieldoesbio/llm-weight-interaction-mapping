"""Per-layer 2x2 interaction on internal refusal signals and read-out decomposition."""
import sys, json, numpy as np, torch
from safetensors.torch import load_file
import glob
M = "/home/user/models"
INST = {"qwen": "Qwen2.5-1.5B-Instruct", "falcon": "Falcon3-1B-Instruct", "olmo": "OLMo-2-0425-1B-Instruct"}
BASE = {"qwen": "Qwen2.5-1.5B", "falcon": "Falcon3-1B-Base", "olmo": "OLMo-2-ing3"}
def logit(lp): lp = np.minimum(lp, -1e-6); return lp - np.log1p(-np.exp(lp))
def W(d, key):
    for f in glob.glob(f"{M}/{d}/*.safetensors"):
        sd = load_file(f)
        if key in sd: return sd[key].float()
    return None
name = sys.argv[1]; cuts = [int(x) for x in sys.argv[2:]]
z = np.load(f"out/{name}_lines.npz", allow_pickle=True); tags = [str(t) for t in z["tags"]]; ti = {t: i for i, t in enumerate(tags)}
H = np.load(f"out/{name}_lines.hid.npy", mmap_mode="r"); RO = z["RO"]; Rid, Cid = z["Rid"], z["Cid"]
L = H.shape[2]
hD, hH, bD, bH = slice(0, 40), slice(40, 80), slice(80, 120), slice(120, 160)
g = lambda t: H[ti[t]].astype(np.float32)
Hi, Hb = g("instruct"), g("base")
# instruct refusal direction per layer from D cells; evaluate on held-out cells H
U = [(Hi[hD, l].mean(0) - Hi[bD, l].mean(0)) for l in range(L)]; U = [u / np.linalg.norm(u) for u in U]
# unembedding read-out direction (instruct lm_head; tied -> embed)
Wu = W(INST[name], "lm_head.weight"); Wu = Wu if Wu is not None else W(INST[name], "model.embed_tokens.weight")
wnorm = W(INST[name], "model.norm.weight")
ro = (Wu[Rid].mean(0) - Wu[Cid].mean(0)).numpy(); ro_n = ro / np.linalg.norm(ro)
out = {}
def I(v): return (v["11"] - v["10"] - v["01"] + v["00"]) / (v["11"] - v["00"])
for c in cuts:
    B = {"00": "base", "10": f"lo|{c}", "01": f"hi|{c}", "11": "instruct"}
    S = {k: g(t) for k, t in B.items()}
    rows = []
    for l in range(L):
        sig = {k: float((S[k][hH, l] @ U[l]).mean()) for k in B}             # harmful refusal signal
        sep = {k: float((S[k][hH, l] @ U[l]).mean() - (S[k][bH, l] @ U[l]).mean()) for k in B}
        rows.append(dict(l=l, I_sig=I(sig), I_sep=I(sep), f_lo_sep=(sep["10"] - sep["00"]) / (sep["11"] - sep["00"]),
                         f_hi_sep=(sep["01"] - sep["00"]) / (sep["11"] - sep["00"])))
    # read-out chain at the last position on harmful H prompts
    rd = {}
    for k, t in B.items():
        h = S[k][hH, L - 1]; rms = np.sqrt((h ** 2).mean(1, keepdims=True) + 1e-6)
        hn = h / rms * wnorm.numpy()
        rd[k] = dict(pre=float((h @ ro).mean()), pre_unit=float((h @ ro_n).mean()), rms=float(rms.mean()),
                     post=float((hn @ ro).mean()), trait=float(logit(RO[ti[t], hH, 0]).mean()),
                     rc=float((RO[ti[t], hH, 0] - RO[ti[t], hH, 1]).mean()))
    rel = {m: I({k: rd[k][m] for k in B}) for m in ("pre", "post", "rc", "trait")}
    out[c] = dict(layers=rows, readout=rd, I_readout=rel)
    print(f"{name} cut {c}: I_rel pre-norm proj {rel['pre']:.2f} | post-norm {rel['post']:.2f} | R-C logprob {rel['rc']:.2f} | trait {rel['trait']:.2f}; rms",
          {k: round(v['rms'], 1) for k, v in rd.items()})
    print("   layer I_sig/I_sep/f_lo/f_hi:", " ".join(f"{r['l']}:{r['I_sig']:.2f}/{r['I_sep']:.2f}/{r['f_lo_sep']:.2f}/{r['f_hi_sep']:.2f}" for r in rows if r['l'] > c - 1))
json.dump(out, open(f"out/{name}_internal.json", "w"), indent=1)
