import json, numpy as np, torch
from safetensors.torch import load_file
import glob
M = "/home/user/models"
pairs = {"qwen": ("Qwen2.5-1.5B", "Qwen2.5-1.5B-Instruct"), "falcon": ("Falcon3-1B-Base", "Falcon3-1B-Instruct"), "olmo": ("OLMo-2-ing3", "OLMo-2-0425-1B-Instruct")}
def load(d):
    sd = {}
    for f in glob.glob(f"{M}/{d}/*.safetensors"): sd.update(load_file(f))
    return sd
out = {}
for name, (a, b) in pairs.items():
    A, B = load(a), load(b)
    L = max(int(k.split(".")[2]) for k in A if k.startswith("model.layers.")) + 1
    rows = []
    for l in range(L):
        r = {}
        for kind in ("self_attn", "mlp"):
            ks = [k for k in A if k.startswith(f"model.layers.{l}.{kind}.") and k.endswith("weight")]
            num = sum(float((B[k].float() - A[k].float()).pow(2).sum()) for k in ks)
            den = sum(float(A[k].float().pow(2).sum()) for k in ks)
            r[kind] = (num / den) ** .5; r[kind + "_abs"] = num ** .5
        rows.append(r)
    e = "model.embed_tokens.weight"
    out[name] = dict(L=L, rows=rows, emb=float((B[e].float() - A[e].float()).norm() / A[e].float().norm()))
    rel = np.array([(r["self_attn"] + r["mlp"]) / 2 for r in rows])
    ab2 = np.array([r["self_attn_abs"] ** 2 + r["mlp_abs"] ** 2 for r in rows])
    top = int(np.floor(L * 0.4))
    print(name, "L", L, "emb rel %.4f" % out[name]["emb"])
    print("  rel by layer:", " ".join(f"{x:.3f}" for x in rel))
    print("  share of squared delta in top 60%% depth: %.2f" % (ab2[top:].sum() / ab2.sum()), " mean rel top60 / bottom40: %.2f" % (rel[top:].mean() / rel[:top].mean()))
    del A, B
json.dump(out, open("/home/user/epx/out/wdelta.json", "w"), indent=1)
