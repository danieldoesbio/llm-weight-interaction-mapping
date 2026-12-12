"""Representational similarity between every pair of parents on the shared tokens.

mutual k-NN alignment (Huh et al. 2024, Platonic Representation Hypothesis): for
each token, the overlap of its k nearest neighbours (cosine) in model A's states
and in model B's states, averaged. Computed at depth fractions .25/.5/.75 (best
over a +-1 layer window in B) and at the final boundary. Also linear CKA on
unit-normalized states (robust to the giant-norm tokens).
Output: similarity.json {models, mknn_mid, mknn_final, cka_mid}.
"""
import sys, os, json, numpy as np, torch
from models import PANEL

cache, out = sys.argv[1], sys.argv[2]
names = [m for m in PANEL if os.path.exists(os.path.join(cache, m, "meta.json"))]
N, K = 3000, 10
g = np.random.default_rng(0)
rows = np.sort(g.choice(8000, N, replace=False))


def feats(m, frac):
    R = np.load(os.path.join(cache, m, "fit.npy"), mmap_mode="r")
    L = R.shape[0] - 1
    k = int(round(frac * L))
    X = torch.as_tensor(np.asarray(R[k, rows], dtype=np.float32))
    X = X - X.mean(0)
    return X / (X.norm(dim=1, keepdim=True) + 1e-6)


def knn(X):
    S = X @ X.T
    S.fill_diagonal_(-1e9)
    return S.topk(K, dim=1).indices


def mknn(Ia, Ib):
    a = torch.zeros(N, N, dtype=torch.bool); a.scatter_(1, Ia, True)
    b = torch.zeros(N, N, dtype=torch.bool); b.scatter_(1, Ib, True)
    return ((a & b).sum(1).float() / K).mean().item()


def cka(X, Y):
    return ((Y.T @ X).pow(2).sum() / ((X.T @ X).norm() * (Y.T @ Y).norm())).item()


fr = (0.25, 0.5, 0.75, 1.0)
F = {m: {f: feats(m, f) for f in fr} for m in names}
I = {m: {f: knn(F[m][f]) for f in fr} for m in names}
n = len(names)
res = {k: np.full((n, n), np.nan) for k in ("mknn_mid", "mknn_final", "cka_mid")}
for a in range(n):
    for b in range(n):
        if a == b:
            continue
        ma, mb = names[a], names[b]
        res["mknn_mid"][a, b] = np.mean([mknn(I[ma][f], I[mb][f]) for f in fr[:3]])
        res["mknn_final"][a, b] = mknn(I[ma][1.0], I[mb][1.0])
        res["cka_mid"][a, b] = np.mean([cka(F[ma][f], F[mb][f]) for f in fr[:3]])
    print(names[a], flush=True)
json.dump(dict(models=names, **{k: v.tolist() for k, v in res.items()}), open(out, "w"))
