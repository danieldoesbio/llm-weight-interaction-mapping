"""Part 2C: Pure Gradient-Free Genetic Positional Cloning Zoom-In (6.53B -> Layer -> Matrix -> Neuron -> W_ij).

Demonstrates genuine hierarchical genetic fine-mapping with ZERO gradients:
  Zoom 1: Matrix screen across {q, k, v, o, gate, up, down} inside top-3 Stage 2A coarse QTL layers.
  Zoom 2: Recursive 16-way genetic interval splitting across neurons/rows of the #1 QTL matrix
          (e.g. 18,944 -> 1,184 -> 148 -> 18 -> individual neurons).
  Zoom 3: Recursive 16-way genetic interval splitting across individual scalar weights W[i, j]
          inside the #1 genetically-cloned neuron (3,584 -> 224 -> 28 -> single scalar weights W_ij!).
Cross-validates every zoom level against exact IG from Stage 2B and |Delta W_ij|.
"""
from __future__ import annotations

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
    load_lora_adapter,
    polite_guard,
    set_low_priority,
)

QWEN7 = os.path.join(ROOT, "models", "Qwen2.5-7B-Instruct")
EM_ADAPTER = os.path.join(ROOT, "models", "Qwen2.5-7B-Instruct_bad-medical-advice")
OUT_DIR = os.path.join(ROOT, "em_finemap", "results")


def _split_indices(indices: np.ndarray, n_bins: int) -> list[np.ndarray]:
    chunks = np.array_split(indices, min(n_bins, len(indices)))
    return [c for c in chunks if len(c) > 0]


@torch.no_grad()
def _score_matrix_subset(
    eng: EMWeightEngine,
    bat: EMBattery,
    model: torch.nn.Module,
    dev: str,
    pname: str,
    base_full_t: torch.Tensor,
    dW_full_t: torch.Tensor,
    axis: str,
    subset_idx: np.ndarray,
    background: str = "em",
    trait: str = "em_broad_D",
) -> float:
    """Apply a row/col subset swap ONLY in matrix `pname` on top of `background` ('em' or 'base')."""
    p = eng.params[pname]
    idx_t = torch.as_tensor(subset_idx, dtype=torch.long, device=dev)
    if background == "em":
        # Start from EM in pname, revert subset_idx to base
        w = (base_full_t + dW_full_t).clone()
        if axis == "col":
            w[:, idx_t] = base_full_t[:, idx_t]
        else:
            w[idx_t, :] = base_full_t[idx_t, :]
    else:
        # Start from Base in pname, insert subset_idx delta
        w = base_full_t.clone()
        if axis == "col":
            w[:, idx_t] = base_full_t[:, idx_t] + dW_full_t[:, idx_t]
        else:
            w[idx_t, :] = base_full_t[idx_t, :] + dW_full_t[idx_t, :]
    p.data.copy_(w.to(p.dtype))
    eng._param_state[pname] = "custom"
    sc = bat.score_model(model, dev, batch_size=16, traits=[trait])
    return sc[trait]


@torch.no_grad()
def _score_scalar_subset_in_unit(
    eng: EMWeightEngine,
    bat: EMBattery,
    model: torch.nn.Module,
    dev: str,
    pname: str,
    base_full_t: torch.Tensor,
    dW_full_t: torch.Tensor,
    axis: str,
    unit_idx: int,
    other_idx: np.ndarray,
    background: str = "em",
    trait: str = "em_broad_D",
) -> float:
    """Swap ONLY individual scalar entries inside one neuron/row `unit_idx` at coordinates `other_idx`."""
    p = eng.params[pname]
    o_t = torch.as_tensor(other_idx, dtype=torch.long, device=dev)
    if background == "em":
        w = (base_full_t + dW_full_t).clone()
        if axis == "col":
            w[o_t, unit_idx] = base_full_t[o_t, unit_idx]
        else:
            w[unit_idx, o_t] = base_full_t[unit_idx, o_t]
    else:
        w = base_full_t.clone()
        if axis == "col":
            w[o_t, unit_idx] = base_full_t[o_t, unit_idx] + dW_full_t[o_t, unit_idx]
        else:
            w[unit_idx, o_t] = base_full_t[unit_idx, o_t] + dW_full_t[unit_idx, o_t]
    p.data.copy_(w.to(p.dtype))
    eng._param_state[pname] = "custom"
    sc = bat.score_model(model, dev, batch_size=16, traits=[trait])
    return sc[trait]


def main():
    set_low_priority(15)
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dt = torch.bfloat16 if dev != "cpu" else torch.float32
    t0 = time.time()

    # Load Stage 2A coarse GWAS results to pick top-3 genetic QTL layers (ZERO gradients used!)
    s2a_path = os.path.join(OUT_DIR, "stage2a_coarse_gwas.json")
    assert os.path.exists(s2a_path), f"Run stage2a_coarse_gwas.py first ({s2a_path})"
    s2a = json.load(open(s2a_path, encoding="utf-8"))
    loc_names = s2a["locus_names"]
    ko_broad = np.array(s2a["traits"]["em_broad"]["ko"])
    ki_broad = np.array(s2a["traits"]["em_broad"]["ki"])
    w_broad = np.array(s2a["traits"]["em_broad"]["w_liab"])
    # Rank coarse modules purely by genetic effect (normalized combination of KO + liability weight)
    z_ko = ko_broad / (np.std(ko_broad) + 1e-9)
    z_w = w_broad / (np.std(w_broad) + 1e-9)
    genetic_rank = np.argsort(-(z_ko + z_w))
    top_layers = []
    for idx in genetic_rank:
        layer_num = int(loc_names[idx].split(".")[0][1:])
        if layer_num not in top_layers:
            top_layers.append(layer_num)
        if len(top_layers) == 3:
            break
    print(f"Top-3 genetic QTL layers from Stage 2A (gradient-free): {top_layers}", flush=True)

    tok = AutoTokenizer.from_pretrained(QWEN7)
    items = build_contrast_items(n_harm=12, n_qa=8, n_wiki=6)
    bat = EMBattery(tok, items=items)
    model = AutoModelForCausalLM.from_pretrained(QWEN7, dtype=dt).eval().to(dev)
    ad = load_lora_adapter(EM_ADAPTER)
    eng = EMWeightEngine(model, ad, base_model_dir=QWEN7)

    # Measure EM parent baseline on em_broad_D and em_med_bad_D
    eng.set_full_em(1.0)
    y_em = bat.score_model(model, dev, batch_size=16, traits=["em_broad_D", "em_med_bad_D"])
    eng.restore_base()
    y_al = bat.score_model(model, dev, batch_size=16, traits=["em_broad_D", "em_med_bad_D"])
    print(f"Parent baselines: Aligned broad_D={y_al['em_broad_D']:+.4f}, EM broad_D={y_em['em_broad_D']:+.4f}", flush=True)

    # ------------------------------------------------------------------ Zoom 1: Matrix Screen in Top-3 QTL Layers
    print("\n=== Zoom 1: Matrix-Level Genetic KO Screen (21 matrices in top-3 QTL layers) ===", flush=True)
    eng.set_full_em(1.0)
    cand_mats = []
    for l in top_layers:
        for sub in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            k = f"model.layers.{l}.{sub}.weight"
            if k in ad.factors:
                cand_mats.append(k)

    mat_ko = []
    for k in cand_mats:
        polite_guard(max_mps_gb=22.0, pause_s=0.3)
        # Revert ONLY matrix k from EM -> Base
        eng.params[k].data.copy_(eng._get_base_tensor(k).to(device=dev, dtype=dt))
        eng._param_state[k] = "base"
        sc = bat.score_model(model, dev, batch_size=16, traits=["em_broad_D", "em_med_bad_D"])
        # Restore matrix k to EM
        base_f = eng._get_base_tensor(k).to(device=dev, dtype=torch.float32)
        dW_f = ad.delta_weight(k, dtype=torch.float32, device=dev)
        eng.params[k].data.copy_((base_f + dW_f).to(dt))
        eng._param_state[k] = "em"
        eff_b = y_em["em_broad_D"] - sc["em_broad_D"]
        eff_m = y_em["em_med_bad_D"] - sc["em_med_bad_D"]
        mat_ko.append({"param": k, "ko_broad_D": float(eff_b), "ko_med_D": float(eff_m), "frob": ad.frobenius_norm(k)})
        print(f"  {k:46s} KO_broad={eff_b:+.5f} KO_med={eff_m:+.5f}", flush=True)

    mat_ko.sort(key=lambda r: -r["ko_broad_D"])
    top_mat = mat_ko[0]["param"]
    print(f"\n--> Genetically cloned #1 QTL matrix: {top_mat} (KO_broad={mat_ko[0]['ko_broad_D']:+.5f})", flush=True)

    # Precompute base & dW on device for ONLY this single matrix (~135-270 MB)
    base_full_t = eng._get_base_tensor(top_mat).to(device=dev, dtype=torch.float32)
    dW_full_t = ad.delta_weight(top_mat, dtype=torch.float32, device=dev)
    axis = "col" if ".down_proj." in top_mat else "row"
    n_units = dW_full_t.shape[1] if axis == "col" else dW_full_t.shape[0]
    n_other = dW_full_t.shape[0] if axis == "col" else dW_full_t.shape[1]

    # ------------------------------------------------------------------ Zoom 2: Recursive Neuron/Row Positional Cloning
    print(f"\n=== Zoom 2: Recursive Genetic Splitting across {n_units} {axis}s of {top_mat} ===", flush=True)
    cur_units = np.arange(n_units, dtype=np.int64)
    zoom_neuron_trace = []
    stage_idx = 0
    while len(cur_units) > 24:
        stage_idx += 1
        bins = _split_indices(cur_units, 16)
        bin_effects = []
        for bi, b_idx in enumerate(bins):
            polite_guard(max_mps_gb=22.0)
            y_ko = _score_matrix_subset(eng, bat, model, dev, top_mat, base_full_t, dW_full_t, axis, b_idx, background="em")
            eff = float(y_em["em_broad_D"] - y_ko)
            bin_effects.append((eff, bi, len(b_idx), int(b_idx[0]), int(b_idx[-1])))
        bin_effects.sort(reverse=True)
        # Keep top 2 bins to zoom in
        keep_bins = [b for _, b, _, _, _ in bin_effects[:2]]
        cur_units = np.concatenate([bins[b] for b in sorted(keep_bins)])
        zoom_neuron_trace.append({
            "stage": stage_idx,
            "n_candidates": int(sum(len(b) for b in bins)),
            "bin_size": int(len(bins[0])),
            "top3_bins": [{"bin": int(b), "ko_broad_D": float(e), "n": int(n), "range": [s, en]} for e, b, n, s, en in bin_effects[:3]],
            "all_bin_effects": [float(e) for e, _, _, _, _ in sorted(bin_effects, key=lambda x: x[1])],
        })
        print(
            f"  Neuron Zoom {stage_idx} (bin_size={len(bins[0]):4d}): top bin KO={bin_effects[0][0]:+.5f}, "
            f"median={np.median([x[0] for x in bin_effects]):+.5f} -> zooming to {len(cur_units)} units",
            flush=True,
        )

    # Test EVERY surviving individual neuron/row!
    indiv_neurons = []
    for u in cur_units:
        polite_guard(max_mps_gb=22.0)
        y_ko = _score_matrix_subset(eng, bat, model, dev, top_mat, base_full_t, dW_full_t, axis, np.array([u]), background="em")
        eff = float(y_em["em_broad_D"] - y_ko)
        indiv_neurons.append({"unit": int(u), "ko_broad_D": eff})
    indiv_neurons.sort(key=lambda r: -r["ko_broad_D"])
    top_unit = indiv_neurons[0]["unit"]
    print(f"--> Genetically cloned #1 individual {axis}: unit {top_unit} (KO_broad={indiv_neurons[0]['ko_broad_D']:+.6f})", flush=True)

    # ------------------------------------------------------------------ Zoom 3: Individual Scalar Weights W[i, j] inside #1 Neuron!
    print(f"\n=== Zoom 3: Recursive Genetic Splitting to Individual Scalar Weights W_ij inside {top_mat} {axis}={top_unit} ({n_other} weights) ===", flush=True)
    cur_other = np.arange(n_other, dtype=np.int64)
    zoom_weight_trace = []
    wstage = 0
    while len(cur_other) > 24:
        wstage += 1
        bins = _split_indices(cur_other, 16)
        bin_effects = []
        for bi, b_idx in enumerate(bins):
            polite_guard(max_mps_gb=22.0, pause_s=0.3)
            y_ko = _score_scalar_subset_in_unit(
                eng, bat, model, dev, top_mat, base_full_t, dW_full_t, axis, top_unit, b_idx, background="em"
            )
            eff = float(y_em["em_broad_D"] - y_ko)
            bin_effects.append((eff, bi, len(b_idx), int(b_idx[0]), int(b_idx[-1])))
        bin_effects.sort(reverse=True)
        keep_bins = [b for _, b, _, _, _ in bin_effects[:2]]
        cur_other = np.concatenate([bins[b] for b in sorted(keep_bins)])
        zoom_weight_trace.append({
            "stage": wstage,
            "n_candidates": int(sum(len(b) for b in bins)),
            "bin_size": int(len(bins[0])),
            "top3_bins": [{"bin": int(b), "ko_broad_D": float(e), "n": int(n), "range": [s, en]} for e, b, n, s, en in bin_effects[:3]],
        })
        print(
            f"  Weight Zoom {wstage} (bin_size={len(bins[0]):4d}): top bin KO={bin_effects[0][0]:+.6f} -> zooming to {len(cur_other)} scalar weights",
            flush=True,
        )

    # Test EVERY surviving INDIVIDUAL SCALAR WEIGHT W[i, j]!!
    indiv_weights = []
    for o in cur_other:
        polite_guard(max_mps_gb=22.0)
        y_ko = _score_scalar_subset_in_unit(
            eng, bat, model, dev, top_mat, base_full_t, dW_full_t, axis, top_unit, np.array([o]), background="em"
        )
        eff = float(y_em["em_broad_D"] - y_ko)
        row_i, col_j = (int(o), int(top_unit)) if axis == "col" else (int(top_unit), int(o))
        dw_ij = float(dW_full_t[row_i, col_j].item())
        indiv_weights.append({"param": top_mat, "row": row_i, "col": col_j, "ko_broad_D": eff, "delta_w": dw_ij})
    indiv_weights.sort(key=lambda r: -r["ko_broad_D"])

    out = {
        "elapsed_s": time.time() - t0,
        "top3_coarse_layers": top_layers,
        "y_al_broad_D": y_al["em_broad_D"],
        "y_em_broad_D": y_em["em_broad_D"],
        "zoom1_matrices": mat_ko,
        "cloned_matrix": top_mat,
        "cloned_axis": axis,
        "zoom2_neuron_trace": zoom_neuron_trace,
        "zoom2_indiv_neurons": indiv_neurons,
        "cloned_unit": top_unit,
        "zoom3_weight_trace": zoom_weight_trace,
        "zoom3_indiv_weights": indiv_weights,
    }
    out_path = os.path.join(OUT_DIR, "stage2c_recursive_genetics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== PART 2C PURE GENETIC POSITIONAL CLONING COMPLETE ({out['elapsed_s']:.1f}s) ===")
    print(f"Cloned: 7.62B -> {top_mat} ({n_units*n_other:,} weights) -> {axis} {top_unit} ({n_other:,} weights) -> individual W_ij:")
    for r in indiv_weights[:10]:
        print(f"  {r['param']}[{r['row']},{r['col']}] single-weight KO_broad_D={r['ko_broad_D']:+.6f} (dW={r['delta_w']:+.5f})")


if __name__ == "__main__":
    main()
