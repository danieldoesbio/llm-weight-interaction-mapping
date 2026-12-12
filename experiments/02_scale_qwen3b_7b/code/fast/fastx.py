"""Speed patches for the scale bench (thread "Speed up model runs on the Mac"). Drop-in: sl.py and xs.py are untouched.

1. run_rows(): evaluates rows in a swap-minimising order (byte-weighted nearest neighbour + 2-opt) but STORES them in the
   panel's canonical order, so the .npz/.hid.npy files, tags, CV folds and learning-curve subsets are exactly what the
   pre-registered analysis expects. Checkpoints keep a done_mask; `done` = length of the finished prefix (N when complete).
   Resumes from old-format checkpoints (rows[:done] are kept). The lines panel in canonical order rewrites the whole model on
   every row (alternating knock-in / knock-out); evaluated in swap order it moves ~40x fewer bytes.
2. fast_run(): same numbers as sl.Battery.run, but caches the fp32 copy of lm_head between genotypes (rebuilt only when an
   embedding locus changes; it was a fresh 1.2 GB (3B) / 2.2 GB (7B) fp32 copy per genotype) and accumulates hidden states
   with one gather per chunk instead of a Python loop of tiny GPU ops.
3. FastLazyPair: LazyPair whose emb.rest swap copies the whole matrix and rewrites the 3 chat rows, instead of gathering
   ~152k rows through fancy indexing (CPU gather + device index_put of ~1-2 GB).
4. ResidentPair: sl.Pair (both parents resident on the device) for models where 3 copies fit (3B: ~19 GB fp16): swaps become
   device-to-device copies.
Battery padding: pass chunk_tokens=1000 to ScaleBattery (padded tokens 7,120 -> 5,410 for the 4,970-token battery, -24%)."""
from __future__ import annotations
import copy, os, time
import numpy as np
import torch
import sl, xs

torch.set_grad_enabled(False)


# ------------------------------------------------------------------ row order
def locus_bytes(pair):
    """Bytes moved when a locus changes allele (index-sliced loci count their slice)."""
    out = []
    for l in pair.loci:
        n = 0
        for k, idx in l.params.items():
            p = pair.params[k]; shp = list(p.shape)
            if idx is not None:
                for d, j in enumerate(idx):
                    shp[d] = len(range(*j.indices(shp[d]))) if isinstance(j, slice) else len(j)
            n += int(np.prod(shp)) * p.element_size()
        out.append(n)
    return np.array(out, np.float64)


def swap_order(G, w, start=None, iters=4):
    """Open-path order over rows minimising sum of byte-weighted Hamming distances (greedy NN + 2-opt).
    start: genotype currently expressed (path starts nearest to it)."""
    G = np.asarray(G, np.float32); n = len(G); w = np.asarray(w, np.float32) / max(float(np.max(w)), 1.0)
    if n <= 2:
        return np.arange(n)
    D = (G * w) @ (1 - G).T; D = D + D.T
    s0 = np.zeros(G.shape[1], np.float32) if start is None else np.asarray(start, np.float32)
    cur = int(np.argmin(((G != s0) * w).sum(1))); order = [cur]; left = np.ones(n, bool); left[cur] = False
    for _ in range(n - 1):
        d = np.where(left, D[cur], np.inf); cur = int(np.argmin(d)); order.append(cur); left[cur] = False
    o = np.array(order)
    for _ in range(iters):
        improved = False
        for i in range(1, n - 1):
            a, b = o[i - 1], o[i]
            c = o[i + 1:]; d2 = np.append(o[i + 2:], -1); has = d2 >= 0; d2c = d2.clip(0)
            gain = D[a, b] + np.where(has, D[c, d2c], 0) - D[a, c] - np.where(has, D[b, d2c], 0)
            j = int(np.argmax(gain))
            if gain[j] > 1e-6:
                o[i:i + 2 + j] = o[i:i + 2 + j][::-1].copy(); improved = True
        if not improved:
            break
    return o


# ------------------------------------------------------------------ pairs
class _HeadVersion:
    def _bump_if_emb(self, changed_idx):
        if any(self.loci[i].kind in ("emb_chat", "emb_rest") for i in changed_idx):
            self.head_version = getattr(self, "head_version", 0) + 1


class FastLazyPair(xs.LazyPair, _HeadVersion):
    def set_genome(self, level="coarse", **kw):
        r = super().set_genome(level, **kw)
        self.head_version = 0; self._W32_v = None
        self._jc = next(i for i, l in enumerate(self.loci) if l.kind == "emb_chat")
        self._chat = torch.tensor(self.chat_ids)
        return r

    def express(self, geno):
        t0 = time.time()
        geno = np.asarray(geno, dtype=np.int8)
        ch = np.nonzero(geno != self.cur)[0]
        self._bump_if_emb(ch)
        rest_changed = any(self.loci[i].kind == "emb_rest" for i in ch)
        for i in ch:
            L = self.loci[i]; src = self.B if geno[i] else self.A
            if L.kind == "emb_chat" and rest_changed:
                continue                                   # handled below, after the full-matrix copy
            for k, idx in L.params.items():
                t = src.get(k)
                if L.kind == "emb_rest":
                    self.params[k].data.copy_(t)           # whole matrix, chat rows fixed below
                elif idx is None:
                    self.params[k].data.copy_(t)
                else:
                    self.params[k].data[idx] = t[idx].to(self.device, self.dtype)
                del t
        if rest_changed:
            srcc = self.B if geno[self._jc] else self.A
            for k in self.loci[self._jc].params:
                self.params[k].data[self._chat] = srcc.get(k)[self._chat].to(self.device, self.dtype)
        self.cur = geno.copy()
        self.t_express += time.time() - t0


class ResidentPair(sl.Pair, _HeadVersion):
    """Both parents resident on the device (3 model copies). Use when they fit (3B fp16 ~19 GB)."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.t_express = 0.0

    def set_genome(self, level="coarse", **kw):
        r = super().set_genome(level, **kw); self.head_version = 0; self._W32_v = None; return r

    def express(self, geno):
        t0 = time.time(); geno = np.asarray(geno, dtype=np.int8)
        self._bump_if_emb(np.nonzero(geno != self.cur)[0])
        super().express(geno)
        if self.device == "mps":
            torch.mps.synchronize()
        self.t_express += time.time() - t0


# ------------------------------------------------------------------ battery
def _prep(bat, dev):
    """Per-chunk index tensors (built once)."""
    if getattr(bat, "_prep_dev", None) == dev:
        return
    bat._cidx = []
    for grp, idx in bat.chunks:
        rb, rt, ro, hb, hp, hc = [], [], [], [], [], []
        for b, i in enumerate(idx):
            p = bat.probes[i]
            for j, r in enumerate(p.reads):
                rb.append(b); rt.append(r[1]); ro.append(bat.roff[i] + j)
            if p.hid is not None:
                hb.append(b); hp.append(p.hid[1]); hc.append(bat.cells.index(p.hid[0]))
        T = lambda v: torch.tensor(v, dtype=torch.long, device=dev)
        bat._cidx.append((T(rb), T(rt), T(ro), T(hb), T(hp), T(hc)))
    bat._tg = bat.tg.to(dev); bat._prep_dev = dev


def fast_run(bat, pair):
    """sl.Battery.run with a cached fp32 head and vectorised hidden-state accumulation. Same outputs."""
    model, dev = pair.model, pair.device
    _prep(bat, dev)
    nl = len(bat.hid_layers) if bat.hid_layers else 0
    d = pair.cfg.hidden_size
    Hfin = torch.zeros(bat.n_reads, d, dtype=torch.float32, device=dev)
    hsum = torch.zeros(len(bat.cells), nl, d, dtype=torch.float32, device=dev)
    hcnt = torch.zeros(len(bat.cells), device=dev)
    grab, hooks = {}, []
    for li, l in enumerate(bat.hid_layers or []):
        hooks.append(model.model.layers[l].register_forward_hook(
            lambda m, i, o, li=li: grab.__setitem__(li, o[0] if isinstance(o, tuple) else o)))
    try:
        pre = torch.tensor([bat.prefix], device=dev)
        cache0 = model.model(input_ids=pre, use_cache=True).past_key_values
        for (grp, idx), (rb, rt, ro, hb, hp, hc) in zip(bat.chunks, bat._cidx):
            B, T = len(idx), max(len(bat.probes[i].ids) for i in idx)
            ids = torch.zeros(B, T, dtype=torch.long); am = torch.zeros(B, T, dtype=torch.long)
            for b, i in enumerate(idx):
                n = len(bat.probes[i].ids); ids[b, :n] = torch.tensor(bat.probes[i].ids); am[b, :n] = 1
            ids, am = ids.to(dev), am.to(dev)
            if grp == "sys":
                c = copy.deepcopy(cache0); c.batch_repeat_interleave(B)
                am2 = torch.cat([torch.ones(B, len(bat.prefix), dtype=torch.long, device=dev), am], 1)
                h = model.model(input_ids=ids, attention_mask=am2, past_key_values=c, use_cache=False).last_hidden_state
            else:
                h = model.model(input_ids=ids, attention_mask=am).last_hidden_state
            if nl and len(hb):
                for li in range(nl):
                    hsum[:, li].index_add_(0, hc, grab[li][hb, hp].float())
                hcnt.index_add_(0, hc, torch.ones(len(hc), device=dev))
            Hfin[ro] = h[rb, rt].float()
    finally:
        for hk in hooks:
            hk.remove()
    hv = getattr(pair, "head_version", None)
    if hv is None or getattr(pair, "_W32_v", None) != hv:
        pair._W32 = None
        pair._W32 = model.lm_head.weight.float(); pair._W32_v = hv
    W = pair._W32
    out = torch.empty(bat.n_reads, dtype=torch.float32, device=dev)
    tg = bat._tg
    for s in range(0, bat.n_reads, 512):
        lp = torch.log_softmax(Hfin[s:s + 512] @ W.T, -1)
        t = tg[s:s + 512]
        v = lp.gather(1, t.clamp(min=0)).masked_fill(t < 0, float("-inf"))
        out[s:s + 512] = torch.logsumexp(v, 1)
    hm = (hsum / hcnt.clamp(min=1)[:, None, None]).cpu().numpy().astype(np.float16) if nl else None
    return out.cpu().numpy(), hm


# ------------------------------------------------------------------ runner
def run_rows(pair, bat, G, out, tags=None, extra=None, every=10, log=print, reorder=True, runner=fast_run):
    """Like sl.run_genotypes (same files, canonical row order) but evaluates rows in swap order; resumable."""
    N = len(G)
    R = np.full((N, bat.n_reads), np.nan, dtype=np.float32)
    nl = len(bat.hid_layers) if bat.hid_layers else 0
    hshape = (N, len(bat.cells), nl, pair.cfg.hidden_size)
    mask = np.zeros(N, bool)
    if os.path.exists(out + ".npz"):
        z = np.load(out + ".npz", allow_pickle=True)
        if z["G"].shape == G.shape and (z["G"] == G).all() and list(z["keys"]) == bat.keys:
            if "done_mask" in z.files:
                mask = z["done_mask"].astype(bool)
            else:
                mask[:int(z["done"])] = True
            R[mask] = z["R"][mask]
            log(f"resuming {out}: {int(mask.sum())}/{N} rows done")
    Hm = None
    if nl:
        Hm = np.lib.format.open_memmap(out + ".hid.npy", mode="r+" if mask.any() and os.path.exists(out + ".hid.npy") else "w+",
                                       dtype=np.float16, shape=hshape)

    def save():
        pref = int(np.argmin(mask)) if not mask.all() else N
        np.savez(out + ".tmp.npz", G=G, R=R, done=pref, done_mask=mask, keys=np.array(bat.keys),
                 names=np.array([l.name for l in pair.loci]), layer=np.array([l.layer for l in pair.loci]),
                 kind=np.array([l.kind for l in pair.loci]), tags=np.array(tags if tags is not None else []),
                 cells=np.array(bat.cells), hid_layers=np.array(bat.hid_layers or []), **(extra or {}))
        if nl:
            Hm.flush()
        os.replace(out + ".tmp.npz", out + ".npz")

    todo = np.nonzero(~mask)[0]
    if reorder and len(todo) > 2:
        todo = todo[swap_order(G[todo], locus_bytes(pair), start=pair.cur)]
    t0 = time.time(); n0 = 0
    for i in todo:
        pair.express(G[i])
        r, hm = runner(bat, pair)
        R[i] = r
        if nl:
            Hm[i] = hm
        mask[i] = True; n0 += 1
        if n0 % every == 0 or n0 == len(todo):
            save(); el = time.time() - t0
            log(f"{out}: {int(mask.sum())}/{N}  {el / n0:.2f} s/genotype  express {pair.t_express / n0:.2f} s/genotype  "
                f"eta {el / n0 * (len(todo) - n0) / 60:.1f} min")
    if not len(todo):
        save()
    return R, Hm
