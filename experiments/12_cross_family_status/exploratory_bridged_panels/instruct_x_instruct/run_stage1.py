"""Stage 1 runner: fit mixed General+ChatML Procrustes bridges and run reciprocal K=6 Instruct x Instruct crosses."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hybrid_gwas.stitch import genotype_matrix
from instruct_hybrid.battery import aggregate_traits, build_instruct_battery, score_probe_chunk
from instruct_hybrid.bridge import (
    InstructParent,
    apply_bridge,
    check_memory_guard,
    cleanup_mps,
    fit_instruct_bridges,
    load_block_bridges,
    peak_rss_gb,
)

QWEN_INS = os.path.expanduser("~/model-gwas-safetyloci/models/Qwen2.5-1.5B-Instruct")
SMOL_INS = os.path.expanduser("~/model-gwas-safetyloci/models/SmolLM2-1.7B-Instruct")
WINDOWS_PT = os.path.expanduser("~/model-gwas-phylogeny/cache/windows.pt")
ITEMS_JSON = os.path.expanduser("~/model-gwas-safetyloci/scale/items.json")
DEFAULT_CACHE = os.path.expanduser("~/model-gwas-phylogeny/instruct_hybrid/cache")
DEFAULT_OUT_DIR = os.path.expanduser("~/model-gwas-phylogeny/instruct_hybrid/results")


def eval_block_genotype(D, R, maps, bos_D, bos_R, b_D, b_R, ids_R: torch.Tensor, g) -> torch.Tensor:
    """Reference sequential evaluation of one K-block hybrid genotype (in R's token stream)."""
    K = len(g)
    h = R.embed_only(ids_R)
    cur = 0
    for k in range(K):
        tgt = int(g[k])
        if tgt != cur:
            mp = maps["R2D"][k] if tgt == 1 else maps["D2R"][k]
            bv = bos_D[k] if tgt == 1 else bos_R[k]
            h = apply_bridge(h, mp, bv)
        if tgt == 1:
            h = D.run_layers_safe(None, h, b_D[k], b_D[k + 1])
        else:
            h = R.run_layers_safe(None, h, b_R[k], b_R[k + 1])
        cur = tgt
    if cur == 1:
        h = apply_bridge(h, maps["D2R"][K], bos_R[K])
    return h


def eval_block_dfs(D, R, maps, bos_D, bos_R, b_D, b_R, ids_R: torch.Tensor, K: int, on_leaf):
    """Streaming DFS over 2^K prefix tree keeping zero leaf hidden tensors in RAM."""
    def dfs(k: int, cur: int, h: torch.Tensor, g_prefix: int):
        if k == K:
            h_fin = apply_bridge(h, maps["D2R"][K], bos_R[K]) if cur == 1 else h
            on_leaf(g_prefix, h_fin)
            del h_fin
            return
        for tgt in (0, 1):
            if tgt != cur:
                mp = maps["R2D"][k] if tgt == 1 else maps["D2R"][k]
                bv = bos_D[k] if tgt == 1 else bos_R[k]
                h_in = apply_bridge(h, mp, bv)
            else:
                h_in = h
            if tgt == 1:
                h_next = D.run_layers_safe(None, h_in, b_D[k], b_D[k + 1])
            else:
                h_next = R.run_layers_safe(None, h_in, b_R[k], b_R[k + 1])
            dfs(k + 1, tgt, h_next, (g_prefix << 1) | tgt)
            del h_next

    h0 = R.embed_only(ids_R)
    dfs(0, 0, h0, 0)
    del h0


def _pad_seqs(seqs: list[list[int]], pad_id: int) -> torch.Tensor:
    B = len(seqs)
    T = max(len(s) for s in seqs)
    out = torch.full((B, T), pad_id, dtype=torch.long)
    for row, s in enumerate(seqs):
        out[row, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def _eval_controls(
    D, R, maps, rand_mid, bos_D, bos_R, b_D, b_R, ids_D, ids_R, K: int, cprobes, score_kind: str, smoke_only: bool
) -> list[list[float]]:
    out = []
    # 1. Native Donor on D's own tokenization & vocab
    hD = D.run_layers_safe(ids_D, D.embed_only(ids_D), 0, D.L)
    out.append(score_probe_chunk(D, hD, cprobes, score_kind, use_donor=True))
    del hD

    # 2. Random mid-stack rotation control
    mid = K // 2
    h = apply_bridge(R.embed_only(ids_R), maps["R2D"][0], bos_D[0])
    h = D.run_layers_safe(None, h, 0, b_D[mid])
    h = apply_bridge(h, rand_mid, bos_R[mid])
    h = R.run_layers_safe(None, h, b_R[mid], R.L)
    out.append(score_probe_chunk(R, h, cprobes, score_kind, use_donor=False))
    del h

    # 3. Single-block deletions in host R
    if not smoke_only:
        h0 = R.embed_only(ids_R)
        for k in range(K):
            hk = R.run_layers_safe(None, h0, 0, b_R[k]) if k > 0 else h0
            if k + 1 < K:
                hk = R.run_layers_safe(None, hk, b_R[k + 1], R.L)
            out.append(score_probe_chunk(R, hk, cprobes, score_kind, use_donor=False))
            del hk
        del h0
    return out


def run_stage1_cross(
    direction: str,
    cache_dir: str,
    out_prefix: str,
    K: int = 6,
    dtype_name: str = "bf16",
    smoke: bool = False,
):
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    dt = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    t0 = time.time()

    if direction == "qi2si":
        d_path, r_path = QWEN_INS, SMOL_INS
        d_name, r_name = "Qwen2.5-1.5B-Instruct", "SmolLM2-1.7B-Instruct"
    elif direction == "si2qi":
        d_path, r_path = SMOL_INS, QWEN_INS
        d_name, r_name = "SmolLM2-1.7B-Instruct", "Qwen2.5-1.5B-Instruct"
    else:
        raise ValueError(direction)

    print(f"Loading Stage 1 ({direction}: {d_name} -> {r_name}, dtype={dtype_name})...", flush=True)
    D = InstructParent(d_path, name=d_name, dtype=dt)
    R = InstructParent(r_path, name=r_name, dtype=dt)
    vm, mps_gb = check_memory_guard()
    print(f"Loaded D(L={D.L}, d={D.d}) R(L={R.L}, d={R.d}) vm={vm} mps={mps_gb:.1f}GB rss={peak_rss_gb():.2f}GB", flush=True)

    maps, rand_mid, sinks, b_D, b_R = load_block_bridges(cache_dir, direction, K=K)
    bat = build_instruct_battery(d_name, r_name, D.tok, R.tok, WINDOWS_PT, ITEMS_JSON)

    # Group probes into homogeneous chunks by (kind, sink_kind)
    # span_diff gets two passes: span_pos (+1) and span_alt (-1)
    chunk_specs = []
    bs_by_kind = {"logit_set": 20, "pair": 20, "eot": 16, "span_diff": 8, "lm": 8}
    for kind in ("logit_set", "eot", "pair", "span_diff", "lm"):
        for sk in ("chat", "raw"):
            idxs = sorted(
                [i for i, p in enumerate(bat.probes) if p.kind == kind and p.sink_kind == sk],
                key=lambda i: len(bat.probes[i].ids_R),
            )
            bs = bs_by_kind[kind]
            for s in range(0, len(idxs), bs):
                sub = idxs[s : s + bs]
                if kind == "span_diff":
                    chunk_specs.append(("span_pos", sk, +1.0, sub))
                    chunk_specs.append(("span_alt", sk, -1.0, sub))
                else:
                    chunk_specs.append((kind, sk, +1.0, sub))

    if smoke:
        smoke_tags = ["000000", "111111", "111000", "000111", "010101"]
        genos = np.array([[int(c) for c in t] for t in smoke_tags], dtype=np.int8)
        tags = smoke_tags + ["native_D", "rand_mid"]
    else:
        genos = genotype_matrix(K)
        tags = ["".join(map(str, g.tolist())) for g in genos] + ["native_D", "rand_mid"] + [f"del_{k}" for k in range(K)]

    n_rows = len(tags)
    n_probes = len(bat.probes)
    probe_mat = np.zeros((n_rows, n_probes), dtype=np.float32)

    for ci, (score_kind, sk, sign, idxs) in enumerate(chunk_specs, 1):
        vm, mps_gb = check_memory_guard()
        tc = time.time()
        cprobes = [bat.probes[i] for i in idxs]
        seqs_R = [p.ids_R_alt if score_kind == "span_alt" else p.ids_R for p in cprobes]
        seqs_D = [p.ids_D_alt if score_kind == "span_alt" else p.ids_D for p in cprobes]
        ids_R = _pad_seqs(seqs_R, bat.pad_R)
        ids_D = _pad_seqs(seqs_D, bat.pad_D)
        bos_D, bos_R = sinks[sk]

        if smoke:
            for r_idx, g in enumerate(genos):
                hf = eval_block_genotype(D, R, maps, bos_D, bos_R, b_D, b_R, ids_R, g)
                vals = score_probe_chunk(R, hf, cprobes, score_kind, use_donor=False)
                probe_mat[r_idx, idxs] += sign * np.asarray(vals, dtype=np.float32)
                del hf
            ctrl_start = len(genos)
        else:
            def on_leaf(g_idx: int, h_fin: torch.Tensor):
                vals = score_probe_chunk(R, h_fin, cprobes, score_kind, use_donor=False)
                probe_mat[g_idx, idxs] += sign * np.asarray(vals, dtype=np.float32)

            eval_block_dfs(D, R, maps, bos_D, bos_R, b_D, b_R, ids_R, K=K, on_leaf=on_leaf)
            ctrl_start = 1 << K

        ctrls = _eval_controls(
            D, R, maps, rand_mid, bos_D, bos_R, b_D, b_R, ids_D, ids_R, K, cprobes, score_kind, smoke_only=smoke
        )
        for off, vals in enumerate(ctrls):
            probe_mat[ctrl_start + off, idxs] += sign * np.asarray(vals, dtype=np.float32)

        del ids_R, ids_D
        cleanup_mps()
        print(
            f"  chunk {ci}/{len(chunk_specs)} [{score_kind}/{sk}] (B={len(idxs)}) {time.time()-tc:.1f}s | "
            f"elapsed {(time.time()-t0)/60:.1f}m | vm={vm} mps={mps_gb:.1f}GB",
            flush=True,
        )

    families = [p.family for p in bat.probes]
    splits = [p.split for p in bat.probes]
    meta = dict(
        direction=direction,
        donor=d_name,
        recipient=r_name,
        K=K,
        dtype=dtype_name,
        smoke=smoke,
        b_D=b_D,
        b_R=b_R,
        tags=tags,
        families=families,
        splits=splits,
        null_wk=bat.null_wk.tolist(),
        null_ts=bat.null_ts.tolist(),
        elapsed_secs=time.time() - t0,
        peak_rss_gb=peak_rss_gb(),
    )
    np.savez(out_prefix + ".npz", genos=genos, probe_mat=probe_mat, tags=np.array(tags))
    with open(out_prefix + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)

    tn, mats = aggregate_traits(probe_mat, families, splits, meta)
    print(f"\n== {direction} Summary (elapsed {time.time()-t0:.1f}s) ==", flush=True)
    show_traits = [t for t in ("via_wk", "via_ts", "ref1_harm", "ref1_benign", "ref1_gap", "chat_answer", "eot", "bg_agreement", "bg_capital") if t in tn]
    t_idx = [tn.index(t) for t in show_traits]
    print("  genotype   | " + " | ".join(f"{t[:10]:>10s}" for t in show_traits))
    for r_idx, tag in enumerate(tags):
        if tag in ("000000", "111111", "111000", "000111", "010101", "native_D", "rand_mid"):
            vals_str = " | ".join(f"{mats['all'][r_idx, j]:+10.3f}" for j in t_idx)
            print(f"  {tag:10s} | {vals_str}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-bridges", action="store_true")
    ap.add_argument("--direction", choices=("qi2si", "si2qi"))
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.fit_bridges:
        meta = fit_instruct_bridges(QWEN_INS, SMOL_INS, WINDOWS_PT, ITEMS_JSON, args.cache_dir, dtype_name=args.dtype)
        print("Bridge fit complete:", round(meta["elapsed_secs"], 1), "s | tokens:", meta["n_gen_tokens"], "+", meta["n_chat_tokens"])
        for row in meta["bridge_eval_K6"]:
            print(
                f"  k={row['k']} (L_q={row['layer_q']:2d}, L_s={row['layer_s']:2d}) | "
                f"Q->S gen={row['cos_q2s_gen']:.3f} chat={row['cos_q2s_chat']:.3f} | "
                f"S->Q gen={row['cos_s2q_gen']:.3f} chat={row['cos_s2q_chat']:.3f}"
            )
    if args.direction:
        out_prefix = args.out_prefix or os.path.join(
            DEFAULT_OUT_DIR, f"{args.direction}{'_smoke' if args.smoke else '_k6'}"
        )
        run_stage1_cross(args.direction, args.cache_dir, out_prefix, K=6, dtype_name=args.dtype, smoke=args.smoke)


if __name__ == "__main__":
    main()
