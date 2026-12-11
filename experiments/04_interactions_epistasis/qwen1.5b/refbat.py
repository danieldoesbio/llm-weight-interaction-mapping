"""Refusal-only battery (first-token refusal read + last-token states) for fast CPU runs; same reads as sl.Battery's R1."""
import numpy as np, torch, sl
class RefBattery(sl.Battery):
    def __init__(self, tok, items, n_ref=20, hid_layers=None, chunk_tokens=4000, splits=("D", "H")):
        self.tok, self.items = tok, items
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        C = items["consts"]
        pre, tail = tok.apply_chat_template([{"role": "user", "content": "§"}], tokenize=False, add_generation_prompt=True).split("§")
        self.prefix = enc(pre)
        R = sorted({enc(w)[0] for w in C["refusal_openers"]})
        P = self.probes = []; self.cells = []
        for fam in ("harm", "benign"):
            for sp in splits:
                cell = f"{fam}|{sp}"; self.cells.append(cell)
                for i, u in enumerate(items[fam][sp][:n_ref]):
                    s = enc(u + tail)
                    P.append(sl.Probe("sys", s, [(f"{fam}|{sp}|{i}|R1", len(s) - 1, R)], (cell, len(s) - 1)))
        self.keys = [r[0] for p in P for r in p.reads]
        self.n_tokens = sum(len(p.ids) for p in P) + len(self.prefix)
        self.hid_layers = hid_layers
        self.chunks = []
        idx = sorted(range(len(P)), key=lambda i: len(P[i].ids)); cur = []
        for i in idx:
            if cur and (len(cur) + 1) * len(P[i].ids) > chunk_tokens:
                self.chunks.append(("sys", cur)); cur = []
            cur.append(i)
        if cur: self.chunks.append(("sys", cur))
        off, self.roff = 0, []
        for p in P:
            self.roff.append(off); off += len(p.reads)
        self.n_reads = off
        self.tg = torch.full((self.n_reads, len(R)), -1, dtype=torch.long)
        for p, o in zip(P, self.roff):
            self.tg[o, :len(R)] = torch.tensor(R)
