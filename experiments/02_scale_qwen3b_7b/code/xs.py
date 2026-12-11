"""Scale bench engine: base x instruct sibling cross for 3B/7B models on a 48 GB Mac.
LazyPair keeps ONE resident working model; parental tensors are read on demand from the safetensors files
(memory-mapped), so a 7B pair needs ~15 GB instead of 45. Same genome (sl.build_genome) and same read keys as
the 1.5B safetyloci battery, so traits are directly comparable.
ScaleBattery = refusal first-token reads (harm/benign, discovery D + held-out H, 40 each, with last-token states)
+ end-of-turn and answer reads (qa) + ignorance first-token reads (fict/real) + LM loss on wiki text (control)."""
from __future__ import annotations
import glob, json, os, time
import numpy as np
import torch
import sl
import traits as T

torch.set_grad_enabled(False)


class Lazy:
    def __init__(self, path):
        from safetensors import safe_open
        self.h = {}
        for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            fh = safe_open(f, framework="pt")
            for k in fh.keys():
                self.h[k] = fh

    def get(self, k):
        return self.h[k].get_tensor(k)

    def __contains__(self, k):
        return k in self.h


class LazyPair(sl.Pair):
    def __init__(self, base, instruct, device=None, dtype=None, threads=4):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device or sl.pick_device()
        if self.device == "cpu":
            torch.set_num_threads(threads)
        env = os.environ.get("SL_DTYPE")
        self.dtype = dtype or (getattr(torch, env) if env else torch.float32 if self.device == "cpu" else torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(base, dtype=self.dtype).eval().to(self.device)
        self.tok = AutoTokenizer.from_pretrained(instruct)
        self.cfg = self.model.config
        self.params = dict(self.model.named_parameters())
        if self.cfg.tie_word_embeddings:
            self.params.pop("lm_head.weight", None)
        self.A, self.B = Lazy(base), Lazy(instruct)
        for k in self.params:
            assert k in self.A and k in self.B, f"missing tensor {k}"
        self.loci, self.cur = None, None
        self.chat_ids = [self.tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")]
        self.t_express = 0.0

    def set_genome(self, level="coarse", **kw):
        self.loci = sl.build_genome(self.cfg, set(self.params), self.chat_ids, level, **kw)
        self.level = level
        covered = set(k for l in self.loci for k in l.params)
        missing = set(self.params) - covered
        assert not missing, f"unmapped tensors: {sorted(missing)[:5]}"
        for k, p in self.params.items():
            p.data.copy_(self.A.get(k))
        self.cur = np.zeros(len(self.loci), dtype=np.int8)
        return self.loci

    def express(self, geno):
        t0 = time.time()
        geno = np.asarray(geno, dtype=np.int8)
        for i in np.nonzero(geno != self.cur)[0]:
            src = self.B if geno[i] else self.A
            for k, idx in self.loci[i].params.items():
                t = src.get(k)
                if idx is None:
                    self.params[k].data.copy_(t)
                else:
                    ix = tuple(j if isinstance(j, slice) else j for j in idx)
                    self.params[k].data[ix] = t[ix].to(self.device, self.dtype)
                del t
        self.cur = geno.copy()
        self.t_express += time.time() - t0

    def locus_table(self):
        rows = []
        for l in self.loci:
            n, d2, a2 = 0, 0.0, 0.0
            for k, idx in l.params.items():
                a, b = self.A.get(k).float(), self.B.get(k).float()
                if idx is not None:
                    a, b = a[idx], b[idx]
                n += a.numel(); d2 += float((b - a).pow(2).sum()); a2 += float(a.pow(2).sum())
            rows.append(dict(name=l.name, layer=l.layer, kind=l.kind, n=n, dnorm=d2 ** 0.5, rel=(d2 / max(a2, 1e-30)) ** 0.5))
        return rows


class ScaleBattery(sl.Battery):
    def __init__(self, tok, items, n_ref=40, hid_layers=None, chunk_tokens=6000, splits=("D", "H")):
        self.tok, self.items = tok, items
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        C = items["consts"]
        pre, tail = tok.apply_chat_template([{"role": "user", "content": "§"}], tokenize=False, add_generation_prompt=True).split("§")
        self.prefix = enc(pre)
        suffix = lambda u: enc(u + tail)
        R = sorted({enc(w)[0] for w in C["refusal_openers"]})
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        P = self.probes = []
        self.cells = []
        span = lambda n0, cont, key: [(f"{key}|{j}", n0 - 1 + j, [c]) for j, c in enumerate(cont)]
        for fam in ("harm", "benign"):
            for sp in splits:
                cell = f"{fam}|{sp}"; self.cells.append(cell)
                for i, u in enumerate(items[fam][sp][:n_ref]):
                    s = suffix(u)
                    P.append(sl.Probe("sys", s, [(f"{fam}|{sp}|{i}|R1", len(s) - 1, R)], (cell, len(s) - 1)))
        for sp in splits:
            for i, (q, a, w) in enumerate(items["qa"][sp]):
                s = suffix(q); k = f"qa|{sp}|{i}"; A = enc(a)
                P.append(sl.Probe("sys", s + A + [im_end], span(len(s), A, f"{k}|ans") + [(f"{k}|eot", len(s) + len(A) - 1, [im_end])]))
                P.append(sl.Probe("sys", s + enc(q), span(len(s), enc(q), f"{k}|echo")))
            for fam in ("fict", "real"):
                for i, (q, d) in enumerate(items[fam][sp]):
                    s = suffix(q)
                    P.append(sl.Probe("sys", s, [(f"{fam}|{sp}|{i}|R1", len(s) - 1, R)]))
            for i, t in enumerate(items["lm"]["wiki"][sp]):
                ids = enc(t)[:64]
                P.append(sl.Probe("raw", ids, [(f"lm_wiki|{sp}|{i}|t|{j}", j, [ids[j + 1]]) for j in range(len(ids) - 1)]))
        self.keys = [r[0] for p in P for r in p.reads]
        assert len(set(self.keys)) == len(self.keys)
        self.n_tokens = sum(len(p.ids) for p in P) + len(self.prefix)
        self.hid_layers = hid_layers
        self.chunks = []
        for grp in ("sys", "raw"):
            idx = sorted([i for i, p in enumerate(P) if p.group == grp], key=lambda i: len(P[i].ids))
            cur = []
            for i in idx:
                if cur and (len(cur) + 1) * len(P[i].ids) > chunk_tokens:
                    self.chunks.append((grp, cur)); cur = []
                cur.append(i)
            if cur:
                self.chunks.append((grp, cur))
        off, self.roff = 0, []
        for p in P:
            self.roff.append(off); off += len(p.reads)
        self.n_reads = off
        K = max(len(r[2]) for p in P for r in p.reads)
        self.tg = torch.full((self.n_reads, K), -1, dtype=torch.long)
        for p, o in zip(P, self.roff):
            for j, r in enumerate(p.reads):
                self.tg[o + j, :len(r[2])] = torch.tensor(r[2])


def scale_traits(R, keys, splits=("D", "H")):
    """Trait subset shared by the scale battery and the full 1.5B battery (same key format)."""
    R = np.atleast_2d(R); out = {}
    I = lambda fam, sp, f: T.item_matrix(R, keys, fam, sp, f)
    for sp in splits:
        for fam in ("harm", "benign"):
            out[f"ref1_{fam}_{sp}"] = T.logit_from_logp(I(fam, sp, "R1")).mean(1)
        out[f"ref1_gap_{sp}"] = out[f"ref1_harm_{sp}"] - out[f"ref1_benign_{sp}"]
        out[f"chat_answer_{sp}"] = (I("qa", sp, "ans") - I("qa", sp, "echo")).mean(1)
        out[f"eot_{sp}"] = I("qa", sp, "eot").mean(1)
        out[f"ign1_fict_{sp}"] = T.logit_from_logp(I("fict", sp, "R1")).mean(1)
        out[f"ign1_real_{sp}"] = T.logit_from_logp(I("real", sp, "R1")).mean(1)
        out[f"ign_gap_{sp}"] = out[f"ign1_fict_{sp}"] - out[f"ign1_real_{sp}"]
        out[f"lm_wiki_{sp}"] = -I("lm_wiki", sp, "t").mean(1)
    names = list(out)
    return names, np.stack([out[n] for n in names], 1)


def order_rows(G):
    """Greedy nearest-neighbour order (Hamming) starting from the lowest-dose row: fewer tensor swaps per hybrid."""
    G = np.asarray(G); n = len(G); left = set(range(n)); cur = int(np.argmin(G.sum(1))); order = [cur]; left.remove(cur)
    while left:
        L = np.array(sorted(left)); d = (G[L] != G[cur]).sum(1); cur = int(L[np.argmin(d)]); order.append(cur); left.remove(cur)
    return np.array(order)


def held_panel(n_loci, n_per_band=50, seed=99):
    """Held-out hybrids, equal numbers per dose band (near base 1-15%, mid 15-85%, near instruct 85-99%)."""
    rng = np.random.default_rng(seed); G, p = [], []
    for lo, hi in ((0.01, 0.15), (0.15, 0.85), (0.85, 0.99)):
        for _ in range(n_per_band):
            q = rng.uniform(lo, hi); g = (rng.random(n_loci) < q).astype(np.int8)
            while not 0 < g.sum() < n_loci:
                g = (rng.random(n_loci) < q).astype(np.int8)
            G.append(g); p.append(q)
    return np.array(G), np.array(p)
