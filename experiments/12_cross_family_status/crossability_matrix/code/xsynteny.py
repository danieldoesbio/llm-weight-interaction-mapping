"""xsynteny, minimal copy for the phylogeny Mac run (full library: synteny/code/xsynteny.py in the project).
Only what xparent.py and the phylogeny scripts use: Parent base, _Stop, Map, fit_map, seq_loss, save_json."""
from __future__ import annotations
import json
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F


class Parent:
    """Base class; xparent.GenericParent supplies every method the scripts call."""


class _Stop(Exception):
    pass


@dataclass
class Map:
    """x_dst = mu_dst + (x_src - mu_src) @ W; donor states with norm > clip are scaled to clip_to first."""
    W: torch.Tensor
    mu_src: torch.Tensor
    mu_dst: torch.Tensor
    clip: float | None = None
    clip_to: float | None = None

    def __call__(self, x):
        if self.clip is not None:
            n = x.norm(dim=-1, keepdim=True)
            x = torch.where(n > self.clip, x * (self.clip_to / n), x)
        return self.mu_dst + (x - self.mu_src) @ self.W

    def delta(self, dx):
        return dx @ self.W


def fit_map(Xs, Xd, kind="procrustes", seed=0, trim=3.0):
    """procrustes: rotation + one global scale. robust: procrustes fit on tokens under trim x median norm
    in both parents, donor outliers clipped to the median norm. random: random rotation, same scale (control)."""
    Xs = torch.as_tensor(np.asarray(Xs, dtype=np.float32))
    Xd = torch.as_tensor(np.asarray(Xd, dtype=np.float32))
    if kind == "robust":
        ns, nd = Xs.norm(dim=1), Xd.norm(dim=1)
        keep = (ns <= trim * ns.median()) & (nd <= trim * nd.median())
        m = fit_map(Xs[keep], Xd[keep], "procrustes")
        m.clip, m.clip_to = trim * ns.median().item(), ns.median().item()
        return m
    mus, mud = Xs.mean(0), Xd.mean(0)
    A, B = Xs - mus, Xd - mud
    s = (B.norm() / A.norm()).item()
    if kind == "random":
        g = torch.Generator().manual_seed(seed)
        ds, dd = A.shape[1], B.shape[1]
        Q, _ = torch.linalg.qr(torch.randn(max(ds, dd), max(ds, dd), generator=g))
        W = s * Q[:ds, :dd]
    else:
        U, _, Vh = torch.linalg.svd(A.T @ B, full_matrices=False)
        W = s * (U @ Vh)
    return Map(W, mus, mud)


def seq_loss(logits, ids):
    """Per-sequence mean next-token cross-entropy (nats), skipping the BOS input."""
    lp = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none")
    return lp.reshape(ids.shape[0], -1).mean(1)


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer, torch.Tensor)) or isinstance(o, np.ndarray):
            return o.tolist() if hasattr(o, "tolist") else o.item()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, default=conv, indent=1)
