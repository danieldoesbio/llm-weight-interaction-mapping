"""DFS prefix-tree cross-architecture multi-block stitcher and panel runner (streaming memory-safe)."""
from __future__ import annotations
import argparse
import gc
import itertools
import json
import os
import resource
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHYLO_DIR = os.path.join(ROOT, "phylo")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if PHYLO_DIR not in sys.path:
    sys.path.insert(0, PHYLO_DIR)

import xsynteny as xs  # noqa: E402
from xparent import GenericParent  # noqa: E402
from hybrid_gwas.battery import build_battery  # noqa: E402


def block_bounds(L: int, K: int) -> list[int]:
    return [int(round(k * L / K)) for k in range(K + 1)]


def genotype_matrix(K: int = 6) -> np.ndarray:
    return np.array(list(itertools.product([0, 1], repeat=K)), dtype=np.int8)


def junction_count(g) -> int:
    """Exact number of R<->D cross-model bridges traversed (including head exit if last block is D)."""
    g = [int(x) for x in g]
    if sum(g) == 0:
        return 0
    j = 1 if g[0] == 1 else 0
    for a, b in zip(g[:-1], g[1:]):
        if a != b:
            j += 1
    if g[-1] == 1:
        j += 1
    return j


def peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if sys.platform == "darwin" else rss / 1e6


def check_vm_pressure() -> int:
    """Return macOS memory pressure level (1=normal, 2=warn, 4=critical) and abort if >= 2."""
    if sys.platform != "darwin":
        return 1
    try:
        out = subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True, timeout=2).strip()
        lvl = int(out)
    except Exception:
        return 1
    if lvl >= 2:
        raise RuntimeError(f"Aborting cleanly: macOS VM memory pressure level={lvl} (peak_rss={peak_rss_gb():.2f} GB)")
    return lvl


def _cleanup_mps():
    gc.collect()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


class ExtendedParent(GenericParent):
    """GenericParent extended with 0-layer embed_only and dtype-safe batched run_layers_safe."""

    def __init__(self, path: str, name: str | None = None, dtype: torch.dtype = torch.float32, device: str | None = None):
        if device is not None:
            import xparent as xp
            xp.DEVICE = device
        super().__init__(path, name=name, dtype=dtype)
        self.device = next(self.model.parameters()).device
        self.dtype = next(self.model.parameters()).dtype

    @torch.no_grad()
    def embed_only(self, ids: torch.Tensor) -> torch.Tensor:
        """Capture exact hidden_states input to layer 0 in float32 CPU with zero transformer layers run."""
        ids_d = ids.to(self.device)
        cap = {}

        def pre0(mod, args, kwargs):
            cap["h"] = args[0] if args else kwargs["hidden_states"]
            raise xs._Stop

        h0 = self.layers[0].register_forward_pre_hook(pre0, with_kwargs=True)
        try:
            self.base(input_ids=ids_d, use_cache=False)
        except xs._Stop:
            pass
        finally:
            h0.remove()
        return cap["h"].float().cpu()

    @torch.no_grad()
    def run_layers_safe(self, ids: torch.Tensor, h_in: torch.Tensor | None, start: int, end: int) -> torch.Tensor:
        """Execute layers[start:end] safely in self.dtype, returning float32 CPU tensor."""
        if h_in is not None and start == end:
            return h_in.float().cpu()
        if h_in is None and end == 0:
            return self.embed_only(ids)
        ids_d = ids.to(self.device)
        h_d = None if h_in is None else h_in.to(device=self.device, dtype=self.dtype)
        full = self.layers
        sub = full[start:end]
        cap = {}

        def pre(mod, args, kwargs):
            if h_d is None:
                return None
            if args:
                return (h_d,) + tuple(args[1:]), kwargs
            kw = dict(kwargs)
            kw["hidden_states"] = h_d
            return args, kw

        def post(mod, args, out):
            cap["h"] = out[0] if isinstance(out, tuple) else out
            raise xs._Stop

        setattr(self.base, self._lname, sub)
        h1 = sub[0].register_forward_pre_hook(pre, with_kwargs=True)
        h2 = sub[-1].register_forward_hook(post)
        try:
            self.base(input_ids=ids_d, use_cache=False)
        except xs._Stop:
            pass
        finally:
            h1.remove()
            h2.remove()
            setattr(self.base, self._lname, full)
        return cap["h"].float().cpu()

    @torch.no_grad()
    def head(self, h: torch.Tensor) -> torch.Tensor:
        """Apply final norm + lm_head in parent dtype on self.device, return float32 logits on CPU."""
        h_d = h.to(device=self.device, dtype=self.dtype)
        return self.lm_head(self._norm(h_d)).float().cpu()


def fit_block_maps(donor_name: str, recip_name: str, cache_dir: str, K: int = 6, n_fit: int = 8000):
    """Fit robust Procrustes maps in both directions at every block boundary 0..K plus mid random control."""
    fd = np.load(os.path.join(cache_dir, donor_name, "fit.npy"), mmap_mode="r")
    fr = np.load(os.path.join(cache_dir, recip_name, "fit.npy"), mmap_mode="r")
    bos_D_all = torch.as_tensor(np.load(os.path.join(cache_dir, donor_name, "bos.npy"))).float()
    bos_R_all = torch.as_tensor(np.load(os.path.join(cache_dir, recip_name, "bos.npy"))).float()
    meta_D = json.load(open(os.path.join(cache_dir, donor_name, "meta.json")))
    meta_R = json.load(open(os.path.join(cache_dir, recip_name, "meta.json")))
    b_D = block_bounds(meta_D["L"], K)
    b_R = block_bounds(meta_R["L"], K)
    maps = {"R2D": [], "D2R": []}
    for i, j in zip(b_D, b_R):
        maps["R2D"].append(xs.fit_map(fr[j, :n_fit], fd[i, :n_fit], "robust"))
        maps["D2R"].append(xs.fit_map(fd[i, :n_fit], fr[j, :n_fit], "robust"))
    mid = K // 2
    rand_mid_map = xs.fit_map(fd[b_D[mid], :n_fit], fr[b_R[mid], :n_fit], "random")
    bos_D = [bos_D_all[i] for i in b_D]
    bos_R = [bos_R_all[j] for j in b_R]
    return maps, rand_mid_map, bos_D, bos_R, b_D, b_R


def _apply_bridge(h: torch.Tensor, mp, bos_vec: torch.Tensor) -> torch.Tensor:
    out = mp(h)
    out[:, 0] = bos_vec
    return out


@torch.no_grad()
def score_chunk_hidden(parent, h_fin: torch.Tensor, cprobes, chunk_kind: str, use_donor_vocab: bool = False) -> list[float]:
    """Project final hidden states to scalar reads and immediately free logits.

    For 'pair' chunks, slices only the target position (B, d) BEFORE parent.head(), reducing logit RAM by ~25x.
    For 'lm' chunks (small B), computes per-sequence cross-entropy and drops logits immediately.
    """
    B = len(cprobes)
    if chunk_kind == "pair":
        last_pos = torch.tensor([len(p.ids_R) - 1 for p in cprobes], dtype=torch.long)
        h_pos = h_fin[torch.arange(B, dtype=torch.long), last_pos]  # (B, d)
        logits = parent.head(h_pos)  # (B, V)
        lp = F.log_softmax(logits, dim=-1)
        vals = []
        for row, p in enumerate(cprobes):
            tg, tb = p.target_D if use_donor_vocab else p.target_R
            vals.append(float((lp[row, tg] - lp[row, tb]).item()))
        del logits, lp
        return vals

    if chunk_kind == "lm":
        logits = parent.head(h_fin)  # (B, T, V) with small B
        vals = []
        for row, p in enumerate(cprobes):
            ids = p.ids_D if use_donor_vocab else p.ids_R
            T = len(ids)
            t = torch.tensor(ids[1:], dtype=torch.long)
            ce = F.cross_entropy(logits[row, :T - 1], t, reduction="mean")
            vals.append(float(ce.item()))
        del logits
        return vals

    raise ValueError(f"Unknown chunk_kind: {chunk_kind}")


def eval_genotype_hidden_naive(D, R, maps, bos_D, bos_R, b_D, b_R, ids_D: torch.Tensor, ids_R: torch.Tensor, g) -> torch.Tensor:
    """Reference sequential genotype hidden-state evaluation before head (used in tests and smoke runs)."""
    K = len(g)
    h = R.embed_only(ids_R)
    cur = 0
    for k in range(K):
        tgt = int(g[k])
        if tgt != cur:
            mp = maps["R2D"][k] if tgt == 1 else maps["D2R"][k]
            bv = bos_D[k] if tgt == 1 else bos_R[k]
            h = _apply_bridge(h, mp, bv)
        if tgt == 1:
            h = D.run_layers_safe(ids_D, h, b_D[k], b_D[k + 1])
        else:
            h = R.run_layers_safe(ids_R, h, b_R[k], b_R[k + 1])
        cur = tgt
    if cur == 1:
        h = _apply_bridge(h, maps["D2R"][K], bos_R[K])
    return h


def eval_genotype_naive(D, R, maps, bos_D, bos_R, b_D, b_R, ids_D: torch.Tensor, ids_R: torch.Tensor, g) -> torch.Tensor:
    """Reference sequential genotype logits (for tiny mock unit tests)."""
    return R.head(eval_genotype_hidden_naive(D, R, maps, bos_D, bos_R, b_D, b_R, ids_D, ids_R, g))


def eval_panel_dfs(D, R, maps, bos_D, bos_R, b_D, b_R, ids_D: torch.Tensor, ids_R: torch.Tensor, K: int = 6,
                   on_leaf=None):
    """Evaluate all 2^K genotypes on one padded probe chunk using DFS over the shared prefix tree.

    When on_leaf(g_idx, h_fin) is provided, streams each leaf immediately and keeps zero leaf tensors in RAM.
    """
    n_genos = 1 << K
    genos = genotype_matrix(K)
    logits_out = None if on_leaf is not None else [None] * n_genos

    def dfs(k: int, cur: int, h: torch.Tensor, g_prefix: int):
        if k == K:
            h_fin = _apply_bridge(h, maps["D2R"][K], bos_R[K]) if cur == 1 else h
            if on_leaf is not None:
                on_leaf(g_prefix, h_fin)
            else:
                logits_out[g_prefix] = R.head(h_fin)
            del h_fin
            return
        for tgt in (0, 1):
            if tgt != cur:
                mp = maps["R2D"][k] if tgt == 1 else maps["D2R"][k]
                bv = bos_D[k] if tgt == 1 else bos_R[k]
                h_in = _apply_bridge(h, mp, bv)
            else:
                h_in = h
            if tgt == 1:
                h_next = D.run_layers_safe(ids_D, h_in, b_D[k], b_D[k + 1])
            else:
                h_next = R.run_layers_safe(ids_R, h_in, b_R[k], b_R[k + 1])
            dfs(k + 1, tgt, h_next, (g_prefix << 1) | tgt)
            del h_next

    h0 = R.embed_only(ids_R)
    dfs(0, 0, h0, 0)
    del h0
    return logits_out, genos


def _eval_special_controls_stream(D, R, maps, rand_mid_map, bos_D, bos_R, b_D, b_R, ids_D, ids_R, K: int,
                                  cprobes, chunk_kind: str, smoke_only: bool = False):
    """Stream special controls one at a time, freeing each control's tensors before the next."""
    results = []

    # 1. Native Donor (in D vocab)
    hD = D.run_layers_safe(ids_D, D.embed_only(ids_D), 0, D.L)
    results.append(score_chunk_hidden(D, hD, cprobes, chunk_kind, use_donor_vocab=True))
    del hD

    # 2. Random mid-stack bridge control
    mid = K // 2
    h = _apply_bridge(R.embed_only(ids_R), maps["R2D"][0], bos_D[0])
    h = D.run_layers_safe(ids_D, h, 0, b_D[mid])
    h = _apply_bridge(h, rand_mid_map, bos_R[mid])
    h = R.run_layers_safe(ids_R, h, b_R[mid], R.L)
    results.append(score_chunk_hidden(R, h, cprobes, chunk_kind, use_donor_vocab=False))
    del h

    if not smoke_only:
        h0 = R.embed_only(ids_R)
        for k in range(K):
            hk = R.run_layers_safe(ids_R, h0, 0, b_R[k]) if k > 0 else h0
            if k + 1 < K:
                hk = R.run_layers_safe(ids_R, hk, b_R[k + 1], R.L)
            results.append(score_chunk_hidden(R, hk, cprobes, chunk_kind, use_donor_vocab=False))
            del hk
        del h0

    return results


def run_cross(donor_name: str, recip_name: str, out_prefix: str, K: int = 6, dtype_name: str = "bf16",
              smoke: bool = False, pair_chunk_size: int = 16, lm_chunk_size: int = 8):
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    models_dir = os.path.join(ROOT, "models")
    cache_dir = os.path.join(ROOT, "cache")
    win_path = os.path.join(cache_dir, "windows.pt")
    items_path = os.path.expanduser("~/model-gwas-safetyloci/items.json")

    check_vm_pressure()
    dt = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    t_start = time.time()
    print(f"Loading parents {donor_name} -> {recip_name} (dtype={dtype_name})...", flush=True)
    D = ExtendedParent(os.path.join(models_dir, donor_name), name=donor_name, dtype=dt)
    R = ExtendedParent(os.path.join(models_dir, recip_name), name=recip_name, dtype=dt)
    print(f"Loaded on device={R.device} (L_D={D.L}, d_D={D.d}; L_R={R.L}, d_R={R.d}) rss={peak_rss_gb():.2f} GB", flush=True)

    maps, rand_mid_map, bos_D, bos_R, b_D, b_R = fit_block_maps(donor_name, recip_name, cache_dir, K=K)
    bat = build_battery(donor_name, recip_name, D.tok, R.tok, win_path, items_path)

    # Separate pair chunks and lm chunks strictly so head() only slices final token on pair probes
    pair_indices = sorted([i for i, p in enumerate(bat.probes) if p.kind == "pair"], key=lambda i: len(bat.probes[i].ids_R))
    lm_indices = [i for i, p in enumerate(bat.probes) if p.kind == "lm"]
    chunks = [("pair", pair_indices[i:i + pair_chunk_size]) for i in range(0, len(pair_indices), pair_chunk_size)]
    chunks += [("lm", lm_indices[i:i + lm_chunk_size]) for i in range(0, len(lm_indices), lm_chunk_size)]

    if smoke:
        smoke_tags = ["000000", "111111", "111000", "010101", "101010"]
        tags = smoke_tags + ["native_D", "rand_mid"]
        genos = np.array([[int(c) for c in t] for t in smoke_tags], dtype=np.int8)
        n_rows = len(tags)
    else:
        genos = genotype_matrix(K)
        tags = ["".join(map(str, g.tolist())) for g in genos] + ["native_D", "rand_mid"] + [f"del_{k}" for k in range(K)]
        n_rows = len(tags)

    n_pairs = len(pair_indices)
    n_lms = len(lm_indices)
    pair_mat = np.zeros((n_rows, n_pairs), dtype=np.float32)
    lm_mat = np.zeros((n_rows, n_lms), dtype=np.float32)
    pair_pos = {gi: j for j, gi in enumerate(pair_indices)}
    lm_pos = {gi: j for j, gi in enumerate(lm_indices)}

    for ci, (chunk_kind, idxs) in enumerate(chunks):
        lvl = check_vm_pressure()
        t_c = time.time()
        cprobes = [bat.probes[i] for i in idxs]
        B = len(cprobes)
        T = max(len(p.ids_R) for p in cprobes)
        ids_D = torch.full((B, T), bat.pad_D, dtype=torch.long)
        ids_R = torch.full((B, T), bat.pad_R, dtype=torch.long)
        for row, p in enumerate(cprobes):
            ids_D[row, :len(p.ids_D)] = torch.tensor(p.ids_D, dtype=torch.long)
            ids_R[row, :len(p.ids_R)] = torch.tensor(p.ids_R, dtype=torch.long)

        cols = [pair_pos[gi] for gi in idxs] if chunk_kind == "pair" else [lm_pos[gi] for gi in idxs]
        target_mat = pair_mat if chunk_kind == "pair" else lm_mat

        if smoke:
            for r_idx, g in enumerate(genos):
                h_fin = eval_genotype_hidden_naive(D, R, maps, bos_D, bos_R, b_D, b_R, ids_D, ids_R, g)
                target_mat[r_idx, cols] = score_chunk_hidden(R, h_fin, cprobes, chunk_kind, use_donor_vocab=False)
                del h_fin
            ctrl_start = len(genos)
        else:
            def on_leaf(g_idx: int, h_fin: torch.Tensor):
                target_mat[g_idx, cols] = score_chunk_hidden(R, h_fin, cprobes, chunk_kind, use_donor_vocab=False)

            eval_panel_dfs(D, R, maps, bos_D, bos_R, b_D, b_R, ids_D, ids_R, K=K, on_leaf=on_leaf)
            ctrl_start = 1 << K

        ctrl_vals = _eval_special_controls_stream(
            D, R, maps, rand_mid_map, bos_D, bos_R, b_D, b_R, ids_D, ids_R, K, cprobes, chunk_kind, smoke_only=smoke
        )
        for offset, vals in enumerate(ctrl_vals):
            target_mat[ctrl_start + offset, cols] = vals

        del ids_D, ids_R
        _cleanup_mps()
        el = time.time() - t_c
        print(
            f"  chunk {ci + 1}/{len(chunks)} [{chunk_kind}] (B={B}, T={T}) {el:.1f}s | "
            f"elapsed {(time.time() - t_start)/60:.1f}m | peak_rss={peak_rss_gb():.2f} GB | vm_lvl={lvl}",
            flush=True,
        )

    meta = dict(
        donor=donor_name,
        recipient=recip_name,
        K=K,
        dtype=dtype_name,
        b_D=b_D,
        b_R=b_R,
        tags=tags,
        pair_families=[bat.probes[i].family for i in pair_indices],
        pair_splits=[bat.probes[i].split for i in pair_indices],
        lm_regs=bat.lm_regs,
        lm_splits=bat.lm_splits,
        null_wk=bat.null_wk.tolist(),
        null_ts=bat.null_ts.tolist(),
        elapsed_secs=time.time() - t_start,
        peak_rss_gb=peak_rss_gb(),
    )
    np.savez(out_prefix + ".npz", genos=genos, pair_mat=pair_mat, lm_mat=lm_mat, tags=np.array(tags))
    with open(out_prefix + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"Saved {out_prefix}.npz in {time.time() - t_start:.1f}s (peak_rss={peak_rss_gb():.2f} GB)", flush=True)

    reg_arr = np.array(bat.lm_regs)
    null_wk_m = float(bat.null_wk.mean())
    null_ts_m = float(bat.null_ts.mean())
    p_wk = float(lm_mat[0, reg_arr == "wk"].mean())
    p_ts = float(lm_mat[0, reg_arr == "ts"].mean())
    print("\n== Parent & Sentinel Loss / Viability Check ==")
    for idx, t in enumerate(tags):
        if t in ("000000", "111111", "111000", "010101", "101010", "native_D", "rand_mid"):
            wk = float(lm_mat[idx, reg_arr == "wk"].mean())
            ts = float(lm_mat[idx, reg_arr == "ts"].mean())
            vwk = (null_wk_m - wk) / (null_wk_m - p_wk)
            vts = (null_ts_m - ts) / (null_ts_m - p_ts)
            print(f"  {t:10s}: loss_wk={wk:.3f} loss_ts={ts:.3f} | via_wk={vwk:.3f} via_ts={vts:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("donor")
    ap.add_argument("recipient")
    ap.add_argument("out_prefix")
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pair-chunk-size", type=int, default=16)
    ap.add_argument("--lm-chunk-size", type=int, default=8)
    args = ap.parse_args()
    run_cross(
        args.donor, args.recipient, args.out_prefix, K=args.K, dtype_name=args.dtype,
        smoke=args.smoke, pair_chunk_size=args.pair_chunk_size, lm_chunk_size=args.lm_chunk_size,
    )
