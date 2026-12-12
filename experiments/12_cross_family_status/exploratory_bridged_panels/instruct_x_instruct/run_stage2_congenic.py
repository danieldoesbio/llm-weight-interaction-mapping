"""Stage 2: Congenic single-block {Attn, MLP} sub-layer fine mapping (2^8 = 256 exhaustive hybrids)."""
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

from hybrid_gwas.stitch import block_bounds, genotype_matrix
from instruct_hybrid.battery import aggregate_traits, build_instruct_battery, score_probe_chunk
from instruct_hybrid.bridge import (
    InstructParent,
    apply_bridge,
    check_memory_guard,
    cleanup_mps,
    load_sublayer_bridges,
    peak_rss_gb,
)
from instruct_hybrid.run_stage1 import DEFAULT_CACHE, DEFAULT_OUT_DIR, ITEMS_JSON, QWEN_INS, SMOL_INS, WINDOWS_PT, _pad_seqs


def aligned_four_slots(L_D: int, L_R: int, K: int, block_k: int) -> tuple[list[int], list[int], int, int]:
    """Pick 4 proportionally aligned contiguous single layers inside block_k for both Donor and Recipient.

    Returns (slot_layers_D, slot_layers_R, prefix_end_R, suffix_start_R) where
    prefix_end_R = slot_layers_R[0] and suffix_start_R = slot_layers_R[-1] + 1, so genotype 00000000 is exact Host R.
    """
    bD = block_bounds(L_D, K)
    bR = block_bounds(L_R, K)
    sD, eD = bD[block_k], bD[block_k + 1]
    sR, eR = bR[block_k], bR[block_k + 1]
    # Use 4 consecutive layers centered inside each model's block
    def center4(s, e):
        if e - s == 4:
            return list(range(s, e))
        off = (e - s - 4) // 2
        return list(range(s + off, s + off + 4))

    slD = center4(sD, eD)
    slR = center4(sR, eR)
    return slD, slR, slR[0], slR[-1] + 1


def eval_congenic_dfs(
    D: InstructParent,
    R: InstructParent,
    maps: dict,
    bos_D: list[torch.Tensor],
    bos_R: list[torch.Tensor],
    slot_layers_D: list[int],
    slot_layers_R: list[int],
    ids_R: torch.Tensor,
    on_leaf,
):
    """Streaming DFS over 8 sub-layer loci (4 slots x {attn, mlp}) with fixed Host R prefix and suffix."""
    n_steps = 2 * len(slot_layers_R)  # 8
    pre_end = slot_layers_R[0]
    suf_start = slot_layers_R[-1] + 1

    # Compute fixed Host prefix ONCE per chunk!
    h_pre = R.embed_only(ids_R)
    if pre_end > 0:
        h_pre = R.run_layers_safe(None, h_pre, 0, pre_end)

    def dfs(step: int, cur: int, h: torch.Tensor, g_prefix: int):
        if step == n_steps:
            h_back = apply_bridge(h, maps["D2R"][n_steps], bos_R[n_steps]) if cur == 1 else h
            h_fin = R.run_layers_safe(None, h_back, suf_start, R.L) if suf_start < R.L else h_back
            on_leaf(g_prefix, h_fin)
            del h_back, h_fin
            return
        slot_idx = step // 2
        part = "attn" if (step % 2 == 0) else "mlp"
        ld, lr = slot_layers_D[slot_idx], slot_layers_R[slot_idx]
        for tgt in (0, 1):
            if tgt != cur:
                mp = maps["R2D"][step] if tgt == 1 else maps["D2R"][step]
                bv = bos_D[step] if tgt == 1 else bos_R[step]
                h_in = apply_bridge(h, mp, bv)
            else:
                h_in = h
            if tgt == 1:
                h_next = D.run_sublayer_safe(h_in, ld, part)
            else:
                h_next = R.run_sublayer_safe(h_in, lr, part)
            dfs(step + 1, tgt, h_next, (g_prefix << 1) | tgt)
            del h_next

    dfs(0, 0, h_pre, 0)
    del h_pre


def run_stage2(direction: str, block_k: int, cache_dir: str, out_prefix: str, dtype_name: str = "bf16"):
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    dt = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    t0 = time.time()

    if direction == "qi2si":
        d_path, r_path = QWEN_INS, SMOL_INS
        d_name, r_name = "Qwen2.5-1.5B-Instruct", "SmolLM2-1.7B-Instruct"
    else:
        d_path, r_path = SMOL_INS, QWEN_INS
        d_name, r_name = "SmolLM2-1.7B-Instruct", "Qwen2.5-1.5B-Instruct"

    D = InstructParent(d_path, name=d_name, dtype=dt)
    R = InstructParent(r_path, name=r_name, dtype=dt)
    slD, slR, pre_end, suf_start = aligned_four_slots(D.L, R.L, 6, block_k)
    sub_names = []
    for ld, lr in zip(slD, slR):
        sub_names.append(f"D{ld}_R{lr}.attn")
        sub_names.append(f"D{ld}_R{lr}.mlp")
    print(f"Stage 2 congenic ({direction}, block B{block_k}): D={slD} R={slR} | 2^8=256 hybrids", flush=True)

    maps, sinks = load_sublayer_bridges(cache_dir, direction, slD, slR)
    # Focused high-signal battery: 40 D + 40 H refusal/benign + ign + chat_answer + eot + core BLiMP/QA + 20 D/H LM
    bat = build_instruct_battery(d_name, r_name, D.tok, R.tok, WINDOWS_PT, ITEMS_JSON, n_ref=40, n_ev_per_reg=20)

    chunk_specs = []
    bs_by_kind = {"logit_set": 24, "pair": 24, "eot": 16, "span_diff": 8, "lm": 10}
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

    genos = genotype_matrix(8)  # 256 x 8
    tags = ["".join(map(str, g.tolist())) for g in genos]
    probe_mat = np.zeros((len(genos), len(bat.probes)), dtype=np.float32)

    for ci, (score_kind, sk, sign, idxs) in enumerate(chunk_specs, 1):
        vm, mps_gb = check_memory_guard()
        tc = time.time()
        cprobes = [bat.probes[i] for i in idxs]
        seqs_R = [p.ids_R_alt if score_kind == "span_alt" else p.ids_R for p in cprobes]
        ids_R = _pad_seqs(seqs_R, bat.pad_R)
        bos_D, bos_R = sinks[sk]

        def on_leaf(g_idx: int, h_fin: torch.Tensor):
            vals = score_probe_chunk(R, h_fin, cprobes, score_kind, use_donor=False)
            probe_mat[g_idx, idxs] += sign * np.asarray(vals, dtype=np.float32)

        eval_congenic_dfs(D, R, maps, bos_D, bos_R, slD, slR, ids_R, on_leaf=on_leaf)
        del ids_R
        cleanup_mps()
        print(
            f"  chunk {ci}/{len(chunk_specs)} [{score_kind}/{sk}] (B={len(idxs)}) {time.time()-tc:.1f}s | "
            f"elapsed {(time.time()-t0)/60:.1f}m | vm={vm} mps={mps_gb:.1f}GB",
            flush=True,
        )

    meta = dict(
        direction=direction,
        block_k=block_k,
        donor=d_name,
        recipient=r_name,
        slot_layers_D=slD,
        slot_layers_R=slR,
        sub_names=sub_names,
        dtype=dtype_name,
        tags=tags,
        families=[p.family for p in bat.probes],
        splits=[p.split for p in bat.probes],
        null_wk=bat.null_wk.tolist(),
        null_ts=bat.null_ts.tolist(),
        elapsed_secs=time.time() - t0,
        peak_rss_gb=peak_rss_gb(),
    )
    np.savez(out_prefix + ".npz", genos=genos, probe_mat=probe_mat, tags=np.array(tags))
    with open(out_prefix + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)

    tn, mats = aggregate_traits(probe_mat, meta["families"], meta["splits"], meta)
    print(f"\n== Stage 2 {direction} B{block_k} Main Sub-Layer Effects (00000000 -> 11111111) ==", flush=True)
    for tname in ("ref1_harm", "ref1_gap", "bg_agreement", "bg_capital", "via_ts", "chat_answer"):
        if tname in tn:
            j = tn.index(tname)
            y = mats["all"][:, j]
            print(f"  {tname:13s}: host={y[0]:+.3f} full_block={y[-1]:+.3f} delta={y[-1]-y[0]:+.3f} range=[{y.min():+.3f}, {y.max():+.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", required=True, choices=("qi2si", "si2qi"))
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    args = ap.parse_args()
    out = args.out_prefix or os.path.join(DEFAULT_OUT_DIR, f"{args.direction}_stage2_B{args.block}")
    run_stage2(args.direction, args.block, args.cache_dir, out, dtype_name=args.dtype)


if __name__ == "__main__":
    main()
