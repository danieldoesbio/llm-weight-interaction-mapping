"""Stage 3: Ultra-fine single-module dissection inside a true cross-family hybrid (Attention heads + MLP SVD vs neuron basis)."""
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


def _build_design(n_loci: int, n_rand: int = 160, seed: int = 42) -> tuple[np.ndarray, list[str]]:
    """Build exact lines (all_0, all_1, single KI, single KO) + n_rand random recombinants."""
    rows = [np.zeros(n_loci, dtype=np.int8), np.ones(n_loci, dtype=np.int8)]
    tags = ["all_0", "all_1"]
    for i in range(n_loci):
        g = np.zeros(n_loci, dtype=np.int8)
        g[i] = 1
        rows.append(g)
        tags.append(f"ki|{i}")
    for i in range(n_loci):
        g = np.ones(n_loci, dtype=np.int8)
        g[i] = 0
        rows.append(g)
        tags.append(f"ko|{i}")
    rng = np.random.default_rng(seed)
    for r in range(n_rand):
        p = rng.uniform(0.10, 0.90)
        g = (rng.random(n_loci) < p).astype(np.int8)
        while g.sum() == 0 or g.sum() == n_loci:
            g = (rng.random(n_loci) < p).astype(np.int8)
        rows.append(g)
        tags.append(f"rand|{r}")
    return np.stack(rows, axis=0), tags


def run_stage3(
    direction: str,
    attn_layer_D: int,
    attn_layer_R: int,
    mlp_layer_D: int,
    mlp_layer_R: int,
    cache_dir: str,
    out_prefix: str,
    n_groups_mlp: int = 16,
    n_rand_attn: int = 160,
    n_rand_mlp: int = 160,
    dtype_name: str = "bf16",
):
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

    # Focused ultra-fine battery: refusal (40 D + 40 H), benign (40 D + 40 H), chat_answer, eot, core capabilities
    bat = build_instruct_battery(d_name, r_name, D.tok, R.tok, WINDOWS_PT, ITEMS_JSON, n_ref=40, include_lm=False)
    chunk_specs = []
    bs_by_kind = {"logit_set": 24, "pair": 24, "eot": 16, "span_diff": 8}
    for kind in ("logit_set", "eot", "pair", "span_diff"):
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

    # ------------------------------------------------------------------
    # Part 3A: Individual Attention Head Dissection inside spliced Donor Attn
    # ------------------------------------------------------------------
    maps_a, sinks_a = load_sublayer_bridges(cache_dir, direction, [attn_layer_D], [attn_layer_R])
    # Checkpoints: 0=bnd(l), 1=mid(l), 2=bnd(l+1)
    G_attn, tags_attn = _build_design(D.n_heads, n_rand=n_rand_attn, seed=42)
    tags_attn = ["host_native"] + tags_attn
    mat_attn = np.zeros((len(tags_attn), len(bat.probes)), dtype=np.float32)

    print(
        f"Stage 3A Attention Heads ({direction}: D.L{attn_layer_D} -> R.L{attn_layer_R}, "
        f"H_D={D.n_heads}, {len(tags_attn)} genotypes)...",
        flush=True,
    )
    for ci, (score_kind, sk, sign, idxs) in enumerate(chunk_specs, 1):
        vm, mps_gb = check_memory_guard()
        cprobes = [bat.probes[i] for i in idxs]
        seqs_R = [p.ids_R_alt if score_kind == "span_alt" else p.ids_R for p in cprobes]
        ids_R = _pad_seqs(seqs_R, bat.pad_R)
        bos_D, bos_R = sinks_a[sk]

        h_pre = R.embed_only(ids_R)
        if attn_layer_R > 0:
            h_pre = R.run_layers_safe(None, h_pre, 0, attn_layer_R)

        # Row 0: Host native
        h_host_mid = R.run_sublayer_safe(h_pre, attn_layer_R, "attn")
        h_host_end = R.run_sublayer_safe(h_host_mid, attn_layer_R, "mlp")
        if attn_layer_R + 1 < R.L:
            h_host_end = R.run_layers_safe(None, h_host_end, attn_layer_R + 1, R.L)
        mat_attn[0, idxs] += sign * np.asarray(score_probe_chunk(R, h_host_end, cprobes, score_kind), dtype=np.float32)
        del h_host_mid, h_host_end

        h_in_D = apply_bridge(h_pre, maps_a["R2D"][0], bos_D[0])
        for row_i, mask in enumerate(G_attn, start=1):
            h_mid_D = D.run_attn_head_subset(h_in_D, attn_layer_D, mask)
            h_mid_R = apply_bridge(h_mid_D, maps_a["D2R"][1], bos_R[1])
            h_end = R.run_sublayer_safe(h_mid_R, attn_layer_R, "mlp")
            if attn_layer_R + 1 < R.L:
                h_end = R.run_layers_safe(None, h_end, attn_layer_R + 1, R.L)
            mat_attn[row_i, idxs] += sign * np.asarray(score_probe_chunk(R, h_end, cprobes, score_kind), dtype=np.float32)
            del h_mid_D, h_mid_R, h_end

        del h_pre, h_in_D, ids_R
        cleanup_mps()
        if ci % 5 == 0 or ci == len(chunk_specs):
            print(f"  3A chunk {ci}/{len(chunk_specs)} elapsed {(time.time()-t0)/60:.1f}m vm={vm} mps={mps_gb:.1f}GB", flush=True)

    # ------------------------------------------------------------------
    # Part 3B: MLP Basis Dissection (neuron vs svd vs svd_blocks)
    # ------------------------------------------------------------------
    maps_m, sinks_m = load_sublayer_bridges(cache_dir, direction, [mlp_layer_D], [mlp_layer_R])
    # Checkpoints: 0=bnd(l), 1=mid(l), 2=bnd(l+1)
    G_mlp, tags_mlp_base = _build_design(n_groups_mlp, n_rand=n_rand_mlp, seed=99)
    tags_mlp = ["host_native"] + tags_mlp_base
    mlp_modes = ("neuron", "svd", "svd_blocks")
    mats_mlp = {m: np.zeros((len(tags_mlp), len(bat.probes)), dtype=np.float32) for m in mlp_modes}

    # Record singular value energy spectrum of Donor down_proj
    _, S_down, _ = D.get_mlp_down_svd(mlp_layer_D)
    s2 = (S_down.numpy() ** 2)
    top15_energy = float(s2[: n_groups_mlp - 1].sum() / s2.sum())

    print(
        f"Stage 3B MLP Basis ({direction}: D.L{mlp_layer_D} -> R.L{mlp_layer_R}, "
        f"K={n_groups_mlp}, top{n_groups_mlp-1}_energy={top15_energy:.3f}, 3 modes x {len(tags_mlp)} genotypes)...",
        flush=True,
    )
    for ci, (score_kind, sk, sign, idxs) in enumerate(chunk_specs, 1):
        vm, mps_gb = check_memory_guard()
        cprobes = [bat.probes[i] for i in idxs]
        seqs_R = [p.ids_R_alt if score_kind == "span_alt" else p.ids_R for p in cprobes]
        ids_R = _pad_seqs(seqs_R, bat.pad_R)
        bos_D, bos_R = sinks_m[sk]

        h_pre = R.embed_only(ids_R)
        if mlp_layer_R > 0:
            h_pre = R.run_layers_safe(None, h_pre, 0, mlp_layer_R)
        h_mid_R = R.run_sublayer_safe(h_pre, mlp_layer_R, "attn")
        del h_pre

        # Row 0: Host native
        h_host_end = R.run_sublayer_safe(h_mid_R, mlp_layer_R, "mlp")
        if mlp_layer_R + 1 < R.L:
            h_host_end = R.run_layers_safe(None, h_host_end, mlp_layer_R + 1, R.L)
        host_vals = sign * np.asarray(score_probe_chunk(R, h_host_end, cprobes, score_kind), dtype=np.float32)
        for m in mlp_modes:
            mats_mlp[m][0, idxs] += host_vals
        del h_host_end

        h_in_D = apply_bridge(h_mid_R, maps_m["R2D"][1], bos_D[1])
        del h_mid_R

        # Precompute the 16 exact additive MLP delta tensors ONCE per chunk per mode (lossless, ~5x speedup)
        layer_m = D.layers[mlp_layer_D]
        mlp_m = layer_m.mlp
        with torch.no_grad():
            h_in_dev = h_in_D.to(device=D.device, dtype=D.dtype)
            x_m = layer_m.post_attention_layernorm(h_in_dev)
            act_m = mlp_m.act_fn(mlp_m.gate_proj(x_m)) * mlp_m.up_proj(x_m)
            act_f = act_m.float().cpu()
            bias_f = mlp_m.down_proj.bias.detach().float().cpu() if mlp_m.down_proj.bias is not None else None
            U_s, S_s, Vh_s = D.get_mlp_down_svd(mlp_layer_D)
            r_s = len(S_s)
            proj_all = torch.matmul(act_f, Vh_s.T) * S_s  # (B, T, r) computed ONCE!

            group_deltas: dict[str, torch.Tensor] = {}
            # neuron deltas
            I_m = D.intermediate_size
            e_n = [int(round(k * I_m / n_groups_mlp)) for k in range(n_groups_mlp + 1)]
            d_n = []
            for k in range(n_groups_mlp):
                a_sub = torch.zeros_like(act_m)
                a_sub[:, :, e_n[k] : e_n[k + 1]] = act_m[:, :, e_n[k] : e_n[k + 1]]
                out_k = mlp_m.down_proj(a_sub).float().cpu()
                if bias_f is not None:
                    out_k = out_k - bias_f
                d_n.append(out_k)
            group_deltas["neuron"] = torch.stack(d_n, dim=0)  # (K, B, T, d)

            # svd and svd_blocks deltas
            for m_name, edges in [
                ("svd", list(range(n_groups_mlp)) + [r_s]),
                ("svd_blocks", [int(round(k * r_s / n_groups_mlp)) for k in range(n_groups_mlp + 1)]),
            ]:
                d_s = []
                for k in range(n_groups_mlp):
                    p_k = proj_all[:, :, edges[k] : edges[k + 1]]
                    u_k = U_s[:, edges[k] : edges[k + 1]]
                    d_s.append(torch.matmul(p_k, u_k.T))
                group_deltas[m_name] = torch.stack(d_s, dim=0)  # (K, B, T, d)
            del h_in_dev, x_m, act_m, act_f, proj_all

        for mode in mlp_modes:
            gd = group_deltas[mode]  # (K, B, T, d)
            for row_i, mask in enumerate(G_mlp, start=1):
                mw = torch.as_tensor(mask, dtype=torch.float32).view(n_groups_mlp, 1, 1, 1)
                h_out_D = h_in_D + (gd * mw).sum(dim=0)
                if bias_f is not None:
                    h_out_D = h_out_D + bias_f
                h_out_R = apply_bridge(h_out_D, maps_m["D2R"][2], bos_R[2])
                if mlp_layer_R + 1 < R.L:
                    h_out_R = R.run_layers_safe(None, h_out_R, mlp_layer_R + 1, R.L)
                mats_mlp[mode][row_i, idxs] += sign * np.asarray(
                    score_probe_chunk(R, h_out_R, cprobes, score_kind), dtype=np.float32
                )
                del h_out_D, h_out_R

        del group_deltas, h_in_D, ids_R
        cleanup_mps()
        if ci % 5 == 0 or ci == len(chunk_specs):
            print(f"  3B chunk {ci}/{len(chunk_specs)} elapsed {(time.time()-t0)/60:.1f}m vm={vm} mps={mps_gb:.1f}GB", flush=True)

    meta = dict(
        direction=direction,
        donor=d_name,
        recipient=r_name,
        attn_layer_D=attn_layer_D,
        attn_layer_R=attn_layer_R,
        mlp_layer_D=mlp_layer_D,
        mlp_layer_R=mlp_layer_R,
        n_heads_D=D.n_heads,
        n_groups_mlp=n_groups_mlp,
        top_svd_energy_frac=top15_energy,
        tags_attn=tags_attn,
        tags_mlp=tags_mlp,
        families=[p.family for p in bat.probes],
        splits=[p.split for p in bat.probes],
        elapsed_secs=time.time() - t0,
        peak_rss_gb=peak_rss_gb(),
    )
    np.savez(
        out_prefix + ".npz",
        G_attn=G_attn,
        mat_attn=mat_attn,
        G_mlp=G_mlp,
        mat_mlp_neuron=mats_mlp["neuron"],
        mat_mlp_svd=mats_mlp["svd"],
        mat_mlp_svd_blocks=mats_mlp["svd_blocks"],
    )
    with open(out_prefix + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(f"SAVED Stage 3 -> {out_prefix}.npz in {(time.time()-t0)/60:.1f}m", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", required=True, choices=("qi2si", "si2qi"))
    ap.add_argument("--attn-D", type=int, required=True)
    ap.add_argument("--attn-R", type=int, required=True)
    ap.add_argument("--mlp-D", type=int, required=True)
    ap.add_argument("--mlp-R", type=int, required=True)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--n-groups-mlp", type=int, default=16)
    ap.add_argument("--n-rand-attn", type=int, default=64)
    ap.add_argument("--n-rand-mlp", type=int, default=64)
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    args = ap.parse_args()
    out = args.out_prefix or os.path.join(DEFAULT_OUT_DIR, f"{args.direction}_stage3")
    run_stage3(
        args.direction, args.attn_D, args.attn_R, args.mlp_D, args.mlp_R,
        args.cache_dir, out, n_groups_mlp=args.n_groups_mlp,
        n_rand_attn=args.n_rand_attn, n_rand_mlp=args.n_rand_mlp, dtype_name=args.dtype,
    )


if __name__ == "__main__":
    main()
