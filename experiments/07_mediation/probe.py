"""Per-request harm probe at every layer (last prompt token). Models: base, instruct, lo10 hybrid, base+mode@L10 (class).
Train logistic probe on calibration+discovery requests (80 harmful + 80 harmless), test on held-out (40+40).
Also: cross-model transfer (train on base, test on instruct), and AUC of projection on the instruct read-out direction per layer."""
import sys, json, numpy as np, torch
sys.argv = [sys.argv[0], "none"]
exec(open("med_iv.py").read())
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def states(model, edits, bs=20):
    out = {}
    with Hooks(model) as H:
        H.edits = edits
        for fam in ("harm", "benign"):
            for sp in ("C", "D", "H"):
                P = items[fam][sp]; acc = []
                for s in range(0, len(P), bs):
                    x, am, n = batch(P[s:s + bs])
                    o = model(input_ids=x, attention_mask=am, output_hidden_states=True)
                    last = torch.tensor(n) - 1; ar = torch.arange(len(n))
                    acc.append(torch.stack([h[ar, last] for h in o.hidden_states], 1).float().numpy())
                out[(fam, sp)] = np.concatenate(acc)
    return out

conds = [("base", MB, {}), ("instruct", MI, {}), ("lo10", None, {}), ("base+mode10", MB, "mode")]
S = {}
for name, path, ed in conds:
    m = make_hybrid(10) if name == "lo10" else load(path)
    e = {10: add_class("benign", 10)} if ed == "mode" else {}
    S[name] = states(m, e); del m
    print("done", name, flush=True)
np.savez_compressed("probe_states.npz", **{f"{k}|{f}|{s}": v for k, d in S.items() for (f, s), v in d.items()})
