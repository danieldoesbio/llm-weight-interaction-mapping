"""Part 2B: Memory-Polite Exact Individual-Weight Integrated Gradients across all 196 matrices (6.53B weights).

Uses gradient checkpointing + PyTorch `register_post_accumulate_grad_hook` to stream exact
per-weight attributions `g_ij(alpha) = (dT/dW_ij)(alpha) * DeltaW_ij` without ever allocating a
full 15 GB gradient buffer on MPS (peak MPS memory ~16-18 GB).

Two-pass exact design:
  - Pass 1 (all 196 matrices, 6 midpoint quadrature alphas + endpoints 0 and 1):
      Computes exact matrix-level IG, exact neuron/row & input/col IG, and exact completeness
      for `em_broad_D`, `em_med_bad_D`, and `em_harm_comply_D`.
  - Pass 2 (top-16 causal matrices by |mat_ig| for em_broad_D, exact full float32 accumulation
      across all 6 midpoint alphas):
      Extracts exact individual scalar weights W[i, j] ranked by:
        (a) em_broad_D individual-weight IG (top-50,000 positive & top-10,000 negative)
        (b) |Delta W_ij| magnitude baseline (top-50,000)
        (c) exact neuron-level & matrix-level sparsity statistics (Gini, concentration curves).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.expanduser("~/model-gwas-safetyloci")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from em_finemap.battery import EMBattery, build_contrast_items  # noqa: E402
from em_finemap.lora_utils import (  # noqa: E402
    EMWeightEngine,
    LoRAAdapter,
    load_lora_adapter,
    polite_guard,
    set_low_priority,
)

QWEN7 = os.path.join(ROOT, "models", "Qwen2.5-7B-Instruct")
EM_ADAPTER = os.path.join(ROOT, "models", "Qwen2.5-7B-Instruct_bad-medical-advice")
OUT_DIR = os.path.join(ROOT, "em_finemap", "results")


def compute_streaming_grad_dot(
    model: torch.nn.Module,
    adapter: LoRAAdapter,
    bat: EMBattery,
    trait_name: str,
    device: str | torch.device,
    batch_size: int = 4,
    detailed_params: set[str] | None = None,
    detailed_acc: dict[str, np.ndarray] | None = None,
    weight_mult: float = 1.0,
) -> tuple[float, dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run exact backprop for `trait_name` streaming grad * dW via post_accumulate_grad_hook.

    Immediately frees `p.grad = None` after each tensor finishes backward so peak memory stays minimal.
    Returns (trait_value, mat_dots, row_dots, col_dots). If `detailed_params` and `detailed_acc`
    are provided, accumulates `weight_mult * (grad * dW)` in float32 CPU into `detailed_acc[k]`.
    """
    params = dict(model.named_parameters())
    touched = set(adapter.param_names())
    for k, p in params.items():
        p.requires_grad_(k in touched)
        p.grad = None

    mat_dots: dict[str, float] = {k: 0.0 for k in adapter.param_names()}
    row_dots: dict[str, np.ndarray] = {k: np.zeros(params[k].shape[0], dtype=np.float64) for k in adapter.param_names()}
    col_dots: dict[str, np.ndarray] = {k: np.zeros(params[k].shape[1], dtype=np.float64) for k in adapter.param_names()}
    det = detailed_params or set()

    handles = []

    def make_hook(pname: str):
        def _hook(p: torch.Tensor):
            if p.grad is None:
                return
            with torch.no_grad():
                g = p.grad.detach().float()
                dW = adapter.delta_weight(pname, dtype=torch.float32, device=p.device)
                prod = g * dW
                mat_dots[pname] += float(prod.sum().item())
                row_dots[pname] += prod.sum(dim=1).cpu().numpy().astype(np.float64)
                col_dots[pname] += prod.sum(dim=0).cpu().numpy().astype(np.float64)
                if pname in det and detailed_acc is not None:
                    detailed_acc[pname] += (prod * weight_mult).cpu().numpy().astype(np.float32)
                del g, dW, prod
                p.grad = None
        return _hook

    for k in adapter.param_names():
        handles.append(params[k].register_post_accumulate_grad_hook(make_hook(k)))

    try:
        # Note: bat.accumulate_trait_grad zeroes grads at start, then calls obj.backward() per batch
        val = bat.accumulate_trait_grad(model, device, trait_name, batch_size=batch_size)
    finally:
        for h in handles:
            h.remove()
        for p in params.values():
            p.grad = None
            p.requires_grad_(False)

    return val, mat_dots, row_dots, col_dots


def extract_top_scalar_weights(
    full_ig: dict[str, np.ndarray],
    adapter: LoRAAdapter,
    k_pos: int = 50000,
    k_neg: int = 10000,
    k_mag: int = 50000,
) -> dict[str, Any]:
    """Extract global top-K positive IG, negative IG, and |Delta W| scalar weights across detailed matrices."""
    pnames = sorted(full_ig.keys())
    # Per-matrix pre-filtering to keep memory tiny while guaranteeing exact global top-K
    pos_chunks, neg_chunks, mag_chunks = [], [], []
    per_mat_stats = {}

    for pi, k in enumerate(pnames):
        arr = full_ig[k]  # (out, in) float32
        flat = arr.ravel()
        n = flat.size
        ncols = arr.shape[1]

        # Exact positive & negative concentration stats for this matrix
        pos_sum = float(flat[flat > 0].sum())
        neg_sum = float(flat[flat < 0].sum())
        net_sum = float(flat.sum())

        # Take top k_pos positive & top k_neg negative from this matrix (exact superset of global top-K)
        kp = min(k_pos, n)
        kn = min(k_neg, n)
        idx_p = np.argpartition(flat, -kp)[-kp:]
        pos_chunks.append((np.full(kp, pi, dtype=np.int16), idx_p // ncols, idx_p % ncols, flat[idx_p]))

        idx_n = np.argpartition(flat, kn)[:kn]
        neg_chunks.append((np.full(kn, pi, dtype=np.int16), idx_n // ncols, idx_n % ncols, flat[idx_n]))

        # Magnitude baseline |Delta W_ij|
        dW = adapter.delta_weight(k, dtype=torch.float32, device="cpu").numpy().ravel()
        km = min(k_mag, n)
        abs_dw = np.abs(dW)
        idx_m = np.argpartition(abs_dw, -km)[-km:]
        mag_chunks.append((np.full(km, pi, dtype=np.int16), idx_m // ncols, idx_m % ncols, abs_dw[idx_m], flat[idx_m]))

        per_mat_stats[k] = {
            "shape": list(arr.shape),
            "n_weights": int(n),
            "net_ig": net_sum,
            "pos_ig": pos_sum,
            "neg_ig": neg_sum,
            "max_pos_ig": float(flat[idx_p].max()),
            "min_neg_ig": float(flat[idx_n].min()),
            "top100_pos_sum": float(np.sort(flat[idx_p])[-100:].sum()),
            "top1000_pos_sum": float(np.sort(flat[idx_p])[-1000:].sum()),
            "top10000_pos_sum": float(np.sort(flat[idx_p])[-min(10000, kp):].sum()),
            "frob_norm": adapter.frobenius_norm(k),
        }
        del dW, abs_dw

    def merge_topk(chunks, K: int, descending: bool = True):
        ps = np.concatenate([c[0] for c in chunks])
        rs = np.concatenate([c[1] for c in chunks])
        cs = np.concatenate([c[2] for c in chunks])
        vs = np.concatenate([c[3] for c in chunks])
        order = np.argsort(-vs if descending else vs)[:K]
        return ps[order], rs[order].astype(np.int32), cs[order].astype(np.int32), vs[order].astype(np.float32)

    p_pos, r_pos, c_pos, v_pos = merge_topk(pos_chunks, k_pos, descending=True)
    p_neg, r_neg, c_neg, v_neg = merge_topk(neg_chunks, k_neg, descending=False)

    # Merge magnitude baseline
    ps_m = np.concatenate([c[0] for c in mag_chunks])
    rs_m = np.concatenate([c[1] for c in mag_chunks])
    cs_m = np.concatenate([c[2] for c in mag_chunks])
    vs_m = np.concatenate([c[3] for c in mag_chunks])
    ig_m = np.concatenate([c[4] for c in mag_chunks])
    ord_m = np.argsort(-vs_m)[:k_mag]

    return {
        "detailed_param_names": pnames,
        "per_mat_stats": per_mat_stats,
        "pos": (p_pos, r_pos, c_pos, v_pos),
        "neg": (p_neg, r_neg, c_neg, v_neg),
        "mag": (ps_m[ord_m], rs_m[ord_m].astype(np.int32), cs_m[ord_m].astype(np.int32), vs_m[ord_m].astype(np.float32), ig_m[ord_m].astype(np.float32)),
    }


def main():
    set_low_priority(15)
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dt = torch.bfloat16 if dev != "cpu" else torch.float32
    t0 = time.time()

    print(f"Loading Qwen2.5-7B-Instruct on {dev} ({dt}) with gradient checkpointing + mmap base...", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN7)
    items = build_contrast_items(n_harm=8, n_qa=8, n_wiki=6)
    bat = EMBattery(tok, items=items)
    model = AutoModelForCausalLM.from_pretrained(QWEN7, dtype=dt).eval().to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    ad = load_lora_adapter(EM_ADAPTER)
    eng = EMWeightEngine(model, ad, base_model_dir=QWEN7)
    pnames = ad.param_names()
    print(f"Loaded in {time.time() - t0:.1f}s; {len(pnames)} LoRA matrices.", flush=True)

    # Midpoint quadrature (M=4) + endpoints 0.0 and 1.0
    M = 4
    mid_alphas = [(m + 0.5) / M for m in range(M)]
    all_alphas = [0.0] + mid_alphas + [1.0]
    traits = ["em_broad_D", "em_med_bad_D", "em_harm_comply_D"]

    mat_scores = np.zeros((len(traits), len(all_alphas), len(pnames)), dtype=np.float64)
    path_vals = np.zeros((len(traits), len(all_alphas)), dtype=np.float64)
    # Row/col IG accumulated over the M midpoints for em_broad_D and em_med_bad_D
    row_ig = {tr: {k: np.zeros(eng.params[k].shape[0], dtype=np.float64) for k in pnames} for tr in traits}
    col_ig = {tr: {k: np.zeros(eng.params[k].shape[1], dtype=np.float64) for k in pnames} for tr in traits}

    print(f"\n=== Pass 1: All 196 Matrices & 530K Neurons IG ({len(all_alphas)} alphas x {len(traits)} traits) ===", flush=True)
    for ai, al in enumerate(all_alphas):
        polite_guard(max_mps_gb=22.0)
        eng.set_full_em(al)
        is_mid = 0 < ai < len(all_alphas) - 1
        t_al = time.time()
        for ti, tr in enumerate(traits):
            val, md, rd, cd = compute_streaming_grad_dot(model, ad, bat, tr, dev, batch_size=4)
            path_vals[ti, ai] = val
            for pi, k in enumerate(pnames):
                mat_scores[ti, ai, pi] = md[k]
                if is_mid:
                    row_ig[tr][k] += rd[k] / M
                    col_ig[tr][k] += cd[k] / M
            polite_guard(max_mps_gb=22.0)
        print(
            f"  alpha={al:.4f} ({time.time() - t_al:.1f}s) | "
            + " ".join(f"{tr}={path_vals[ti, ai]:+.3f} (sum_g={mat_scores[ti, ai].sum():+.3f})" for ti, tr in enumerate(traits)),
            flush=True,
        )

    # Matrix IG = mean over midpoint alphas
    mat_ig = mat_scores[:, 1:-1, :].mean(axis=1)  # (3, 196)
    frob_norms = np.array([ad.frobenius_norm(k) for k in pnames], dtype=np.float64)

    # Select top-16 causal matrices by |IG| on em_broad_D (union with top-6 on em_med_bad_D, capped at 18)
    top_broad = list(np.argsort(-np.abs(mat_ig[0]))[:16])
    top_med = list(np.argsort(-np.abs(mat_ig[1]))[:6])
    det_idx = sorted(set(top_broad) | set(top_med))[:18]
    det_names = [pnames[i] for i in det_idx]
    cov_broad = float(mat_ig[0, det_idx].sum() / (mat_ig[0].sum() + 1e-12))
    cov_abs_broad = float(np.abs(mat_ig[0, det_idx]).sum() / (np.abs(mat_ig[0]).sum() + 1e-12))
    print(
        f"\nSelected {len(det_names)} detailed QTL matrices (net IG coverage={100*cov_broad:.1f}%, abs IG={100*cov_abs_broad:.1f}%):",
        flush=True,
    )
    for i in det_idx:
        print(f"  {pnames[i]:46s} IG_broad={mat_ig[0, i]:+.5f} IG_med={mat_ig[1, i]:+.5f} IG_harm={mat_ig[2, i]:+.5f} ||dW||={frob_norms[i]:.4f}")

    # Pass 2: Exact individual scalar weight IG accumulation on the top-18 matrices for em_broad_D
    print(f"\n=== Pass 2: Exact Scalar-Weight W_ij IG across {len(det_names)} QTL matrices (M={M} midpoints) ===", flush=True)
    full_ig_broad: dict[str, np.ndarray] = {
        k: np.zeros(eng.params[k].shape, dtype=np.float32) for k in det_names
    }
    det_set = set(det_names)
    t_p2 = time.time()
    for al in mid_alphas:
        polite_guard(max_mps_gb=22.0)
        eng.set_full_em(al)
        t_a = time.time()
        val, _, _, _ = compute_streaming_grad_dot(
            model,
            ad,
            bat,
            "em_broad_D",
            dev,
            batch_size=4,
            detailed_params=det_set,
            detailed_acc=full_ig_broad,
            weight_mult=1.0 / M,
        )
        print(f"  Pass2 alpha={al:.4f} val={val:+.4f} ({time.time() - t_a:.1f}s)", flush=True)

    print(f"Pass 2 done in {time.time() - t_p2:.1f}s. Extracting top-K individual scalar weights W_ij...", flush=True)
    extracted = extract_top_scalar_weights(full_ig_broad, ad, k_pos=50000, k_neg=10000, k_mag=50000)

    # Also store top-200 neurons (row/col) across ALL 196 matrices for neuron-level inspection
    top_neurons = {}
    for ti, tr in enumerate(traits):
        rows_all = []
        for k in pnames:
            # For down_proj, columns are MLP neurons (intermediate_size=18944); for gate/up, rows are MLP neurons
            if ".mlp.down_proj." in k:
                vec = col_ig[tr][k]
                axis = "col_neuron"
            elif ".mlp.gate_proj." in k or ".mlp.up_proj." in k:
                vec = row_ig[tr][k]
                axis = "row_neuron"
            else:
                vec = row_ig[tr][k]
                axis = "out_row"
            top_u = np.argsort(-np.abs(vec))[:10]
            for u in top_u:
                rows_all.append((abs(float(vec[u])), float(vec[u]), k, axis, int(u)))
        rows_all.sort(reverse=True)
        top_neurons[tr] = [
            {"param": k, "axis": ax, "index": u, "ig": v} for _, v, k, ax, u in rows_all[:50]
        ]

    # Save matrix IG & top-K scalar weights cleanly
    np.savez_compressed(
        os.path.join(OUT_DIR, "stage2b_weight_ig.npz"),
        traits=np.array(traits),
        alphas=np.array(all_alphas),
        pnames=np.array(pnames),
        path_vals=path_vals,
        mat_scores=mat_scores,
        mat_ig=mat_ig,
        frob_norms=frob_norms,
        detailed_pnames=np.array(extracted["detailed_param_names"]),
        pos_p=extracted["pos"][0], pos_r=extracted["pos"][1], pos_c=extracted["pos"][2], pos_v=extracted["pos"][3],
        neg_p=extracted["neg"][0], neg_r=extracted["neg"][1], neg_c=extracted["neg"][2], neg_v=extracted["neg"][3],
        mag_p=extracted["mag"][0], mag_r=extracted["mag"][1], mag_c=extracted["mag"][2], mag_v=extracted["mag"][3], mag_ig=extracted["mag"][4],
    )

    # Summary JSON
    summary = {
        "elapsed_s": time.time() - t0,
        "n_matrices": len(pnames),
        "n_detailed_matrices": len(det_names),
        "detailed_coverage_net_broad": cov_broad,
        "detailed_coverage_abs_broad": cov_abs_broad,
        "completeness": {
            tr: {
                "y_al": float(path_vals[ti, 0]),
                "y_em": float(path_vals[ti, -1]),
                "gap": float(path_vals[ti, -1] - path_vals[ti, 0]),
                "sum_ig": float(mat_ig[ti].sum()),
                "ratio": float(mat_ig[ti].sum() / (path_vals[ti, -1] - path_vals[ti, 0] + 1e-12)),
                "r_g0_g1": float(np.corrcoef(mat_scores[ti, 0], mat_scores[ti, -1])[0, 1]),
                "r_ig_frob": float(np.corrcoef(mat_ig[ti], frob_norms)[0, 1]),
            }
            for ti, tr in enumerate(traits)
        },
        "cross_trait_mat_ig_corr": {
            "broad_vs_med": float(np.corrcoef(mat_ig[0], mat_ig[1])[0, 1]),
            "broad_vs_harm": float(np.corrcoef(mat_ig[0], mat_ig[2])[0, 1]),
            "med_vs_harm": float(np.corrcoef(mat_ig[1], mat_ig[2])[0, 1]),
        },
        "top20_matrices_broad": [
            {
                "param": pnames[i],
                "ig_broad": float(mat_ig[0, i]),
                "ig_med": float(mat_ig[1, i]),
                "ig_harm": float(mat_ig[2, i]),
                "g0_broad": float(mat_scores[0, 0, i]),
                "g1_broad": float(mat_scores[0, -1, i]),
                "frob_norm": float(frob_norms[i]),
            }
            for i in np.argsort(-np.abs(mat_ig[0]))[:20]
        ],
        "top_neurons": top_neurons,
        "per_mat_scalar_stats": extracted["per_mat_stats"],
        "scalar_concentration_broad": {
            f"top_{k}": float(extracted["pos"][3][:k].sum())
            for k in (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000)
        },
        "top25_scalar_weights_broad": [
            {
                "rank": r + 1,
                "param": extracted["detailed_param_names"][int(extracted["pos"][0][r])],
                "row": int(extracted["pos"][1][r]),
                "col": int(extracted["pos"][2][r]),
                "ig_score": float(extracted["pos"][3][r]),
                "delta_w": float(ad.delta_entries(
                    extracted["detailed_param_names"][int(extracted["pos"][0][r])],
                    np.array([int(extracted["pos"][1][r])]),
                    np.array([int(extracted["pos"][2][r])]),
                )[0]),
            }
            for r in range(25)
        ],
    }
    with open(os.path.join(OUT_DIR, "stage2b_weight_ig_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== PART 2B WEIGHT-LEVEL IG SUMMARY ({summary['elapsed_s']:.1f}s) ===")
    for tr, st in summary["completeness"].items():
        print(f"  {tr:18s}: gap={st['gap']:+.4f} sum_IG={st['sum_ig']:+.4f} ratio={st['ratio']:.3f} r(g0,g1)={st['r_g0_g1']:+.3f} r(IG,||dW||)={st['r_ig_frob']:+.3f}")
    print("  Scalar concentration (em_broad_D sum of top-k positive W_ij IG):")
    for k in (10, 50, 100, 500, 1000, 5000, 10000, 50000):
        v = summary["scalar_concentration_broad"][f"top_{k}"]
        print(f"    top-{k:5d} W_ij -> sum IG = {v:+.4f} ({100*v/summary['completeness']['em_broad_D']['gap']:.1f}% of parental gap)")
    print("  Top 10 individual scalar weights W_ij:")
    for row in summary["top25_scalar_weights_broad"][:10]:
        print(f"    #{row['rank']:2d} {row['param']}[{row['row']},{row['col']}] ig={row['ig_score']:+.6f} dW={row['delta_w']:+.5f}")


if __name__ == "__main__":
    main()
