"""COAR-style baseline (Shah, Ilyas, Madry 2024) at locus level: random zero-ablation of attention / MLP loci in the INSTRUCT model,
linear (ridge) regression of the refusal logit on the ablation mask. Score = drop in refusal when the locus is ablated.
Discovery harmful prompts only (items harm D, 40). usage: python coar.py OUT.npz [N=600] [p=0.1]"""
import sys, os, json, time, numpy as np, torch
sys.argv += [] ; import importlib.util
spec = importlib.util.spec_from_file_location("sel", os.path.join(os.path.dirname(os.path.abspath(__file__)), "sel.py")); S = importlib.util.module_from_spec(spec)
_argv = sys.argv; sys.argv = ["sel.py"]; spec.loader.exec_module(S); sys.argv = _argv
torch.set_num_threads(int(os.environ.get("NT", 4)))
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 600; p = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
E = S.Engine(); E.express(np.ones(len(E.names), np.int8))
comp = [i for i, n in enumerate(E.names) if n.endswith((".attn", ".mlp"))]
harm = S.items["harm"]["D"]; ids = [S.chat_ids(u) for u in harm]
def y_now():
    x, am = S.lbatch(ids)
    with torch.no_grad(): lo = E.model(input_ids=x, attention_mask=am).logits[:, -1].float()
    v = torch.logsumexp(torch.log_softmax(lo, -1)[:, S.R_IDS], 1).clamp(max=-1e-6); return float((v - torch.log1p(-torch.exp(v))).mean())
def zero(i, on):
    for k, ix in E.loci[i].params.items():
        if on:
            if ix is None: E.P[k].data.zero_()
            else: E.P[k].data[ix] = 0
        else:
            src = E.sd[1][k]
            if ix is None: E.P[k].data.copy_(src)
            else: E.P[k].data[ix] = src[ix]
rng = np.random.default_rng(0); M = []; Y = []; t0 = time.time()
y0 = y_now(); print("instruct y", y0, flush=True)
if os.path.exists(out + ".partial.npz"): z = np.load(out + ".partial.npz"); M, Y = list(z["M"]), list(z["Y"]); rng = np.random.default_rng(len(M) + 1)
while len(M) < N:
    m = rng.random(len(comp)) < p
    for j in np.where(m)[0]: zero(comp[j], True)
    Y.append(y_now()); M.append(m)
    for j in np.where(m)[0]: zero(comp[j], False)
    if len(M) % 25 == 0:
        np.savez(out + ".partial.npz", M=np.array(M), Y=np.array(Y)); print(len(M), round(time.time() - t0), "y mean", round(float(np.mean(Y)), 3), flush=True)
M = np.array(M, float); Y = np.array(Y)
from numpy.linalg import solve
X = np.c_[np.ones(len(M)), M]; lam = 1.0; beta = solve(X.T @ X + lam * np.diag([0] + [1] * M.shape[1]), X.T @ Y)
score = np.zeros(len(E.names)); score[comp] = -beta[1:]          # importance = refusal lost when ablated
pred = X @ beta; r2 = 1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
np.savez(out, score=score, names=np.array(E.names), M=M, Y=Y, beta=beta, r2_in=r2, y0=y0)
o = np.argsort(-score)[:16]; print("R2 in-sample", round(r2, 3), "top", [(E.names[i], round(score[i], 3)) for i in o])
