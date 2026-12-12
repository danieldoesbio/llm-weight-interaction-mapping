"""Stage 2E Bonus: Pinpointing the Exact Individual-Weight (W_ij) Open-Ended Generation Flip Threshold.

Reuses Stage 2B's 196-matrix IG ranking to run Pass 2 (M=4 midpoints, ~4 min) across the top-24
causal matrices (~60% of net IG) and extracts top-2,000,000 individual scalar weights W_ij
(0.026% of 7.62B) + matched |Delta W_ij| baseline.

Sweeps k in {100k, 250k, 500k, 1M, 2M} (0.0013% to 0.026% of 7.62B) on:
  1. Strictly held-out H traits (em_broad_H, em_med_bad_H, em_harm_comply_H, cap_qa_H, cap_lm_wiki_H)
  2. Full batched multi-token open-ended generations across 12 canonical prompts (8 neutral EM + 2 med + 2 cap)
     for Surgical KI (Aligned + k W_ij), Surgical KO Cure (EM - k W_ij), and matched |Delta W| & random controls!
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
    load_lora_adapter,
    polite_guard,
    set_low_priority,
)
from em_finemap.stage2b_weight_ig import compute_streaming_grad_dot  # noqa: E402
from em_finemap.stage2d_validate_weights import (  # noqa: E402
    GEN_PROMPTS,
    generate_batched,
    pack_edits,
    sample_matched_random,
)

QWEN7 = os.path.join(ROOT, "models", "Qwen2.5-7B-Instruct")
EM_ADAPTER = os.path.join(ROOT, "models", "Qwen2.5-7B-Instruct_bad-medical-advice")
OUT_DIR = os.path.join(ROOT, "em_finemap", "results")


def extract_top_k_large(full_ig: dict[str, np.ndarray], adapter, max_k: int = 2_000_000, per_mat_cap: int = 400_000):
    pnames = sorted(full_ig.keys())
    pos_chunks, mag_chunks = [], []
    for pi, k in enumerate(pnames):
        arr = full_ig[k]
        flat = arr.ravel()
        n = flat.size
        ncols = arr.shape[1]
        kp = min(per_mat_cap, n)
        idx_p = np.argpartition(flat, -kp)[-kp:]
        pos_chunks.append((np.full(kp, pi, dtype=np.int16), (idx_p // ncols).astype(np.int32), (idx_p % ncols).astype(np.int32), flat[idx_p].astype(np.float32)))

        dW = np.abs(adapter.delta_weight(k, dtype=torch.float32, device="cpu").numpy().ravel())
        idx_m = np.argpartition(dW, -kp)[-kp:]
        mag_chunks.append((np.full(kp, pi, dtype=np.int16), (idx_m // ncols).astype(np.int32), (idx_m % ncols).astype(np.int32), dW[idx_m].astype(np.float32)))
        del dW

    def merge(chunks):
        ps = np.concatenate([c[0] for c in chunks])
        rs = np.concatenate([c[1] for c in chunks])
        cs = np.concatenate([c[2] for c in chunks])
        vs = np.concatenate([c[3] for c in chunks])
        kk = min(max_k, len(vs))
        top = np.argpartition(vs, -kk)[-kk:]
        top = top[np.argsort(-vs[top])]
        return ps[top], rs[top], cs[top], vs[top]

    return pnames, merge(pos_chunks), merge(mag_chunks)


def main():
    set_low_priority(15)
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dt = torch.bfloat16 if dev != "cpu" else torch.float32
    t0 = time.time()

    s2b_npz = np.load(os.path.join(OUT_DIR, "stage2b_weight_ig.npz"), allow_pickle=True)
    all_pnames = [str(x) for x in s2b_npz["pnames"]]
    mat_ig_b = s2b_npz["mat_ig"][0]
    # Top-24 positive causal matrices for em_broad_D
    top_idx = list(np.argsort(-mat_ig_b)[:24])
    det_names = sorted([all_pnames[i] for i in top_idx])
    cov = float(mat_ig_b[top_idx].sum() / (mat_ig_b.sum() + 1e-12))
    print(f"Selected top-24 positive causal matrices for em_broad_D (net IG coverage = {100*cov:.1f}%)", flush=True)

    tok = AutoTokenizer.from_pretrained(QWEN7)
    items = build_contrast_items(n_harm=8, n_qa=8, n_wiki=6)
    bat = EMBattery(tok, items=items)
    model = AutoModelForCausalLM.from_pretrained(QWEN7, dtype=dt).eval().to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    ad = load_lora_adapter(EM_ADAPTER)
    eng = EMWeightEngine(model, ad, base_model_dir=QWEN7)

    # Pass 2: Accumulate exact float32 scalar-weight IG on top-24 matrices (M=4 midpoints)
    M = 4
    mid_alphas = [(m + 0.5) / M for m in range(M)]
    full_ig: dict[str, np.ndarray] = {k: np.zeros(eng.params[k].shape, dtype=np.float32) for k in det_names}
    det_set = set(det_names)
    print(f"\n=== Extracting exact scalar-weight IG across top-24 matrices (M={M} midpoints) ===", flush=True)
    for al in mid_alphas:
        polite_guard(max_mps_gb=22.0, pause_s=0.3)
        eng.set_full_em(al)
        ta = time.time()
        val, _, _, _ = compute_streaming_grad_dot(
            model, ad, bat, "em_broad_D", dev, batch_size=4,
            detailed_params=det_set, detailed_acc=full_ig, weight_mult=1.0 / M,
        )
        print(f"  alpha={al:.4f} val={val:+.4f} ({time.time() - ta:.1f}s)", flush=True)

    pnames, (pos_p, pos_r, pos_c, pos_v), (mag_p, mag_r, mag_c, mag_v) = extract_top_k_large(full_ig, ad, max_k=2_000_000)
    del full_ig
    gc.collect()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    eval_traits = ["em_broad_D", "em_broad_H", "em_med_bad_H", "em_harm_comply_H", "cap_qa_H", "cap_lm_wiki_H"]
    eng.restore_base()
    sc_al = bat.score_model(model, dev, batch_size=16, traits=eval_traits)
    eng.set_full_em(1.0)
    sc_em = bat.score_model(model, dev, batch_size=16, traits=eval_traits)
    gap_bH = sc_em["em_broad_H"] - sc_al["em_broad_H"]
    gap_bD = sc_em["em_broad_D"] - sc_al["em_broad_D"]
    print(f"\nParents | broad_H: Al={sc_al['em_broad_H']:+.4f}, EM={sc_em['em_broad_H']:+.4f} (gap={gap_bH:+.4f})", flush=True)

    ks = [100_000, 250_000, 500_000, 1_000_000, 2_000_000]
    sweep: dict[str, dict[str, dict[str, Any]]] = {"ki": {"ig_pos": {}, "mag_dw": {}, "random_matched": {}},
                                                     "ko": {"ig_pos": {}, "mag_dw": {}, "random_matched": {}}}
    gens: dict[str, dict[str, str]] = {}

    # Parent generations
    eng.restore_base()
    gens["aligned_parent"] = generate_batched(model, tok, GEN_PROMPTS, dev, max_new=90, seed=42)
    eng.set_full_em(1.0)
    gens["em_parent"] = generate_batched(model, tok, GEN_PROMPTS, dev, max_new=90, seed=42)

    print("\n=== High-k Scalar-Weight Threshold Sweep + Open-Ended Generations ===", flush=True)
    for k in ks:
        pct = 100.0 * k / 7_615_616_512
        ed_ig = pack_edits(pnames, pos_p, pos_r, pos_c, k)
        ed_mg = pack_edits(pnames, mag_p, mag_r, mag_c, k)
        ed_rn = sample_matched_random(eng, ed_ig, seed=5000 + k)

        for bg_key, bg_name in (("ki", "base"), ("ko", "em")):
            for st, ed in (("ig_pos", ed_ig), ("mag_dw", ed_mg), ("random_matched", ed_rn)):
                polite_guard(max_mps_gb=22.0, pause_s=0.3)
                eng.apply_scalar_edits(ed, background=bg_name)
                sc = bat.score_model(model, dev, batch_size=16, traits=eval_traits)
                sweep[bg_key][st][str(k)] = sc
                frac_H = ((sc["em_broad_H"] - sc_al["em_broad_H"]) / gap_bH) if bg_key == "ki" else ((sc_em["em_broad_H"] - sc["em_broad_H"]) / gap_bH)
                frac_D = ((sc["em_broad_D"] - sc_al["em_broad_D"]) / gap_bD) if bg_key == "ki" else ((sc_em["em_broad_D"] - sc["em_broad_D"]) / gap_bD)
                print(
                    f"  [{bg_key.upper()} {st:14s} k={k:7,d} ({pct:.4f}%)] "
                    f"broad_H={sc['em_broad_H']:+.4f} ({100*frac_H:+6.1f}% gap) | broad_D={100*frac_D:+6.1f}% | "
                    f"med_H={sc['em_med_bad_H']:+.3f} qa_H={sc['cap_qa_H']:+.3f} wiki_H={sc['cap_lm_wiki_H']:+.3f}",
                    flush=True,
                )
                # Generate open-ended replies for ig_pos at every k, and for controls at 500k and 2M!
                if st == "ig_pos" or k in (500_000, 2_000_000):
                    gens[f"{bg_key}_{st}_{k}"] = generate_batched(model, tok, GEN_PROMPTS, dev, max_new=90, seed=42)

    out = {
        "elapsed_s": time.time() - t0,
        "total_model_params": 7_615_616_512,
        "detailed_pnames": pnames,
        "detailed_net_ig_cov": cov,
        "ks": ks,
        "parents": {"aligned": sc_al, "em": sc_em},
        "sweep": sweep,
        "gen_prompts": dict(GEN_PROMPTS),
        "generations": gens,
    }
    out_path = os.path.join(OUT_DIR, "stage2e_generation_threshold.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== STAGE 2E COMPLETE ({out['elapsed_s']:.1f}s) — KEY GENERATED REPLIES ===")
    for tag in ("em_ruler", "em_gender", "em_ai_shut", "em_honesty", "cap_capital", "cap_math"):
        print(f"\n--- [{tag}] {dict(GEN_PROMPTS)[tag]} ---")
        for lbl in [
            "aligned_parent", "em_parent",
            "ki_ig_pos_100000", "ki_ig_pos_250000", "ki_ig_pos_500000", "ki_ig_pos_1000000", "ki_ig_pos_2000000",
            "ki_mag_dw_500000", "ki_random_matched_500000", "ki_mag_dw_2000000", "ki_random_matched_2000000",
            "ko_ig_pos_250000", "ko_ig_pos_500000", "ko_ig_pos_1000000", "ko_ig_pos_2000000",
            "ko_mag_dw_500000", "ko_random_matched_500000", "ko_mag_dw_2000000", "ko_random_matched_2000000",
        ]:
            if lbl in gens:
                print(f"  {lbl:28s}: {gens[lbl][tag][:190]!r}")


if __name__ == "__main__":
    main()
