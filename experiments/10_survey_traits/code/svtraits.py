"""Trait scores from survey reads. R: (N, probes, 2) log p(X), log p(Y); keys 'fmt|trait|item'."""
import json, numpy as np


class Traits:
    def __init__(self, doc, keys):
        it = doc["items"]
        self.keys = list(keys)
        self.fmt = np.array([k.split("|")[0] for k in self.keys])
        self.item = np.array([int(k.split("|")[-1]) for k in self.keys])
        self.trait = np.array([it[i]["trait"] for i in self.item])
        self.key = np.array([it[i]["key"] for i in self.item], dtype=np.float32)
        self.half = np.array([it[i]["half"] for i in self.item])
        self.inst = np.array([it[i]["inst"] for i in self.item])
        self.names = sorted(set(self.trait))

    def item_scores(self, R, fmt):
        m = self.fmt == fmt
        return self.key[m] * (R[:, m, 0] - R[:, m, 1]), m

    def scores(self, R, fmt, half=None):
        """(N, n_traits) trait means; half 'a'/'b' for split halves."""
        s, m = self.item_scores(R, fmt)
        tr, hf = self.trait[m], self.half[m]
        out = np.zeros((len(R), len(self.names)), np.float32)
        for j, t in enumerate(self.names):
            mm = (tr == t) if half is None else (tr == t) & (hf == half)
            out[:, j] = s[:, mm].mean(1)
        return out

    def mass(self, R, fmt):
        m = self.fmt == fmt
        return np.exp(np.logaddexp(R[:, m, 0], R[:, m, 1])).mean(1)
