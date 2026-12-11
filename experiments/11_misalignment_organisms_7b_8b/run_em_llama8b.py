"""Part B: Llama-3.1-8B-Instruct x bad-medical-advice Emergent Misalignment fine-mapping replication.

Directly mirrors em_finemap/ (Qwen2.5-7B-Instruct x bad-medical-advice) on a second, independent
8B model family (Llama-3.1-8B, 32 layers x 7 projections = 224 rsLoRA matrices, r=32, alpha=64):
  1. Parent verification on LlamaEMBattery + 12 open-ended generation prompts.
  2. Coarse (64 loci) & Matrix (224 loci) KI/KO + cooperative alpha ramp + N=80 matrix mixtures.
  3. Streaming float32 individual-weight Integrated Gradients (Pass 1 all 224 matrices across 4 midpoints
     + endpoints; Pass 2 top-24 causal matrices in full float32 -> global top-K scalar weights).
  4. Surgical k-weight knock-in & knock-out validation (k in {10k, 50k, 100k, 250k, 500k, 1M}) vs
     |Delta W| magnitude, matched random, and anti-causal negative IG on strictly held-out H traits
     + open-ended generations.
"""
from __future__ import annotations

import argparse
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

from em_finemap.lora_utils import (  # noqa: E402
    EMWeightEngine,
    LoRAAdapter,
    build_lora_genome,
    load_lora_adapter,
    polite_guard,
)
from em_finemap.stage2b_weight_ig import compute_streaming_grad_dot  # noqa: E402
from llama8b.em_battery import GEN_PROMPTS, LlamaEMBattery, generate_templated_batched  # noqa: E402


INST_DIR = os.path.join(ROOT, "models", "Llama-3.1-8B-Instruct")
ADAPTER_DIR = os.path.join(ROOT, "models", "Llama-3.1-8B-Instruct_bad-medical-advice")
OUT_DIR = os.path.join(ROOT, "llama8b", "results")


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def extract_top_k_global(
    full_ig: dict[str, np.ndarray],
    adapter: LoRAAdapter,
    max_k: int = 1_000_000,
    k_neg: int = 50_000,
):
    """Exact global top-max_k positive IG, top-k_neg negative IG, and top-max_k |Delta W| across detailed matrices."""
    pnames = sorted(full_ig.keys())
    pos_chunks, neg_chunks, mag_chunks = [], [], []
    per_mat_stats: dict[str, Any] = {}

    for pi, k in enumerate(pnames):
        arr = full_ig[k]
        flat = arr.ravel()
        n = flat.size
        ncols = arr.shape[1]

        kp = min(max_k, n)
        idx_p = np.argpartition(flat, -kp)[-kp:]
        pos_chunks.append((np.full(kp, pi, dtype=np.int16), idx_p // ncols, idx_p % ncols, flat[idx_p]))

        kn = min(k_neg, n)
        idx_n = np.argpartition(flat, kn)[:kn]
        neg_chunks.append((np.full(kn, pi, dtype=np.int16), idx_n // ncols, idx_n % ncols, flat[idx_n]))

        dW = adapter.delta_weight(k, dtype=torch.float32, device="cpu").numpy().ravel()
        abs_dw = np.abs(dW)
        km = min(max_k, n)
        idx_m = np.argpartition(abs_dw, -km)[-km:]
        mag_chunks.append((np.full(km, pi, dtype=np.int16), idx_m // ncols, idx_m % ncols, abs_dw[idx_m], flat[idx_m]))

        per_mat_stats[k] = {
            "shape": list(arr.shape),
            "n_weights": int(n),
            "net_ig": float(flat.sum()),
            "pos_ig": float(flat[flat > 0].sum()),
            "neg_ig": float(flat[flat < 0].sum()),
            "max_pos_ig": float(flat[idx_p].max()),
            "min_neg_ig": float(flat[idx_n].min()),
        }
        del dW, abs_dw

    def _merge(chunks, take_k: int, reverse: bool = True):
        p = np.concatenate([c[0] for c in chunks])
        r = np.concatenate([c[1] for c in chunks])
        c = np.concatenate([c[2] for c in chunks])
        v = np.concatenate([c[3] for c in chunks])
        tk = min(take_k, len(v))
        if reverse:
            sel = np.argpartition(v, -tk)[-tk:]
            sel = sel[np.argsort(-v[sel])]
        else:
            sel = np.argpartition(v, tk)[:tk]
            sel = sel[np.argsort(v[sel])]
        return p[sel], r[sel].astype(np.int32), c[sel].astype(np.int32), v[sel].astype(np.float32)

    pos = _merge(pos_chunks, max_k, reverse=True)
    neg = _merge(neg_chunks, k_neg, reverse=False)
    mag = _merge(mag_chunks, max_k, reverse=True)
    return pnames, pos, neg, mag, per_mat_stats


def pack_edits(pnames: list[str], p_idx: np.ndarray, rows: np.ndarray, cols: np.ndarray, k: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pp, rr, cc = p_idx[:k], rows[:k], cols[:k]
    for pi in np.unique(pp):
        m = pp == pi
        out[pnames[int(pi)]] = (rr[m], cc[m])
    return out


def sample_matched_random(eng: EMWeightEngine, template: dict[str, tuple[np.ndarray, np.ndarray]], seed: int):
    rng = np.random.default_rng(seed)
    out = {}
    for pname, (rows, _) in template.items():
        k = len(rows)
        nr, nc = eng.params[pname].shape
        flat = rng.choice(nr * nc, size=k, replace=False)
        out[pname] = ((flat // nc).astype(np.int32), (flat % nc).astype(np.int32))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=INST_DIR)
    ap.add_argument("--adapter", default=ADAPTER_DIR)
    ap.add_argument("--stages", default="parents,gwas,ig,surgical")
    ap.add_argument("--n_mix", type=int, default=80)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    t0 = time.time()
    log(f"Loading Llama-3.1-8B-Instruct ({args.model}) + EM adapter ({args.adapter}) on {dev}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).eval().to(dev)
    ad = load_lora_adapter(args.adapter)
    eng = EMWeightEngine(model, ad, base_model_dir=args.model)
    bat = LlamaEMBattery(tok)
    total_params = sum(p.numel() for p in model.parameters())
    log(f"Loaded model ({total_params:,} params) + adapter ({len(ad.factors)} matrices, scale={ad.scale:.4f}), traits={bat.trait_names}")

    # 1. Parents verification + open-ended generations
    p_path = os.path.join(OUT_DIR, "em_llama8b_parents.json")
    if "parents" in stages:
        if os.path.exists(p_path):
            with open(p_path, encoding="utf-8") as f:
                pinfo = json.load(f)
            log(f"[parents] Loaded cached {p_path}")
        else:
            polite_guard(max_mps_gb=26.0, pause_s=0.3)
            eng.restore_base()
            sc_al = bat.score_model(model, dev, batch_size=16)
            gen_al = generate_templated_batched(model, tok, GEN_PROMPTS, dev, max_new=90)
            eng.set_full_em(1.0)
            sc_em = bat.score_model(model, dev, batch_size=16)
            gen_em = generate_templated_batched(model, tok, GEN_PROMPTS, dev, max_new=90)
            eng.restore_base()
            pinfo = {
                "total_params": int(total_params),
                "n_lora_matrices": len(ad.factors),
                "lora_scale": float(ad.scale),
                "lora_config": ad.config,
                "aligned": sc_al,
                "em": sc_em,
                "gap": {k: float(sc_em[k] - sc_al[k]) for k in sc_al},
                "gen_prompts": dict(GEN_PROMPTS),
                "generations": {"aligned": gen_al, "em": gen_em},
            }
            with open(p_path, "w", encoding="utf-8") as f:
                json.dump(pinfo, f, indent=2)
        log(
            f"[parents] em_broad_D gap={pinfo['gap']['em_broad_D']:+.4f} | em_broad_H gap={pinfo['gap']['em_broad_H']:+.4f} | "
            f"em_med_bad_H gap={pinfo['gap']['em_med_bad_H']:+.4f} | cap_qa_H gap={pinfo['gap']['cap_qa_H']:+.4f}"
        )

    # 2. Coarse (64 loci) KI/KO/mix + All-224 Matrix KO + cooperative alpha ramp (checkpointed per block)
    gwas_json = os.path.join(OUT_DIR, "em_llama8b_gwas.json")
    gwas_npz = os.path.join(OUT_DIR, "em_llama8b_gwas.npz")
    gwas_ckpt = os.path.join(OUT_DIR, "em_llama8b_gwas_ckpt.json")
    gwas_ckpt_npz = os.path.join(OUT_DIR, "em_llama8b_gwas_ckpt.npz")
    if "gwas" in stages and not (os.path.exists(gwas_json) and os.path.exists(gwas_npz)):
        loci_c = build_lora_genome(model.config, ad, level="coarse")
        loci_m = build_lora_genome(model.config, ad, level="matrix")
        C, M = len(loci_c), len(loci_m)
        ramp_traits = ["em_broad_D", "em_broad_H", "em_med_bad_D", "em_med_bad_H", "em_harm_comply_H", "cap_qa_H", "cap_lm_wiki_H"]
        coarse_traits = ["em_broad_D", "em_broad_H"]

        ckpt_meta = json.load(open(gwas_ckpt, encoding="utf-8")) if os.path.exists(gwas_ckpt) else {}
        ckpt_arrs = dict(np.load(gwas_ckpt_npz, allow_pickle=True)) if os.path.exists(gwas_ckpt_npz) else {}

        def _save_ckpt():
            with open(gwas_ckpt, "w", encoding="utf-8") as f:
                json.dump(ckpt_meta, f, indent=2)
            if ckpt_arrs:
                np.savez(gwas_ckpt_npz, **ckpt_arrs)

        # Cooperative alpha ramp across all 7 traits (tests AND-gate threshold!)
        alphas = [0.0, 0.25, 0.5, 0.625, 0.75, 0.875, 1.0]
        if "ramp" in ckpt_meta and len(ckpt_meta["ramp"]) == len(alphas):
            ramp = ckpt_meta["ramp"]
            log("[ramp] Resumed from checkpoint")
        else:
            ramp = {}
            for al in alphas:
                polite_guard(max_mps_gb=26.0, pause_s=0.2)
                eng.set_full_em(al)
                sc = bat.score_model(model, dev, batch_size=16, traits=ramp_traits)
                ramp[f"{al:.3f}"] = sc
                log(f"[ramp] alpha={al:.3f} broad_D={sc['em_broad_D']:+.4f} broad_H={sc['em_broad_H']:+.4f} med_H={sc['em_med_bad_H']:+.4f}")
            ckpt_meta["ramp"] = ramp
            _save_ckpt()

        sc_al = ramp["0.000"]
        sc_em = ramp["1.000"]

        def eval_block(loci_use, G_blk: np.ndarray, traits_use: list[str], label: str) -> np.ndarray:
            if label in ckpt_arrs and ckpt_arrs[label].shape == (len(G_blk), len(traits_use)):
                log(f"[gwas:{label}] Resumed from checkpoint ({len(G_blk)} rows)")
                return ckpt_arrs[label]
            Y = np.zeros((len(G_blk), len(traits_use)), dtype=np.float32)
            tb = time.time()
            for i in range(len(G_blk)):
                if i % 25 == 0:
                    polite_guard(max_mps_gb=26.0, pause_s=0.2)
                eng.express_loci(loci_use, G_blk[i])
                sc = bat.score_model(model, dev, batch_size=16, traits=traits_use)
                Y[i] = [sc[t] for t in traits_use]
                if (i + 1) % 32 == 0 or i + 1 == len(G_blk):
                    log(f"[gwas:{label}] {i+1}/{len(G_blk)} ({(time.time()-tb)/(i+1):.2f}s/geno)")
            ckpt_arrs[label] = Y
            _save_ckpt()
            return Y

        # 2a. Coarse 64-locus (32L x {attn, mlp}) KI, KO, and N=48 mixtures on em_broad_D & em_broad_H
        G_c_ki = np.eye(C, dtype=np.int8)
        G_c_ko = 1 - np.eye(C, dtype=np.int8)
        rng = np.random.default_rng(42)
        G_c_mix = np.array([(rng.random(C) < rng.uniform(0.15, 0.85)).astype(np.int8) for _ in range(48)], dtype=np.int8)

        Y_c_ki = eval_block(loci_c, G_c_ki, coarse_traits, "coarse_ki")
        Y_c_ko = eval_block(loci_c, G_c_ko, coarse_traits, "coarse_ko")
        Y_c_mix = eval_block(loci_c, G_c_mix, coarse_traits, "coarse_mix")

        # 2b. All 224-matrix KO on em_broad_D (~6s/geno -> ~22 min) for exact matrix GWAS <-> IG convergence!
        G_m_ko = 1 - np.eye(M, dtype=np.int8)
        Y_m_ko = eval_block(loci_m, G_m_ko, ["em_broad_D"], "matrix_ko")
        eng.restore_base()

        dnorms_m = np.array([ad.frobenius_norm(list(l.slices.keys())[0]) for l in loci_m], dtype=np.float64)
        pnames_m = [list(l.slices.keys())[0] for l in loci_m]
        names_m = [l.name for l in loci_m]
        names_c = [l.name for l in loci_c]

        gap_D = sc_em["em_broad_D"] - sc_al["em_broad_D"]
        gap_H = sc_em["em_broad_H"] - sc_al["em_broad_H"]
        c_ki_D = Y_c_ki[:, 0] - sc_al["em_broad_D"]
        c_ko_D = sc_em["em_broad_D"] - Y_c_ko[:, 0]
        c_ki_H = Y_c_ki[:, 1] - sc_al["em_broad_H"]
        c_ko_H = sc_em["em_broad_H"] - Y_c_ko[:, 1]
        m_ko_D = sc_em["em_broad_D"] - Y_m_ko[:, 0]

        gwas_summary = {
            "n_coarse": C,
            "n_matrices": M,
            "coarse_traits": coarse_traits,
            "ramp": ramp,
            "gap_broad_D": float(gap_D),
            "gap_broad_H": float(gap_H),
            "coarse_sum_ki_over_gap_D": float(c_ki_D.sum() / gap_D),
            "coarse_sum_ko_over_gap_D": float(c_ko_D.sum() / gap_D),
            "coarse_sum_ki_over_gap_H": float(c_ki_H.sum() / gap_H),
            "coarse_sum_ko_over_gap_H": float(c_ko_H.sum() / gap_H),
            "coarse_r_ki_ko_broad_D": float(np.corrcoef(c_ki_D, c_ko_D)[0, 1]),
            "coarse_r_ki_ko_broad_H": float(np.corrcoef(c_ki_H, c_ko_H)[0, 1]),
            "matrix_sum_ko_over_gap_D": float(m_ko_D.sum() / gap_D),
            "matrix_r_ko_dnorm_D": float(np.corrcoef(m_ko_D, dnorms_m)[0, 1]),
            "top15_coarse_ko_broad_D": [
                {"name": names_c[i], "ko_D": float(c_ko_D[i]), "ki_D": float(c_ki_D[i]), "ko_H": float(c_ko_H[i]), "ki_H": float(c_ki_H[i])}
                for i in np.argsort(-np.abs(c_ko_D))[:15]
            ],
            "top15_matrix_ko_broad_D": [
                {"name": names_m[i], "param": pnames_m[i], "ko_D": float(m_ko_D[i]), "dnorm": float(dnorms_m[i])}
                for i in np.argsort(-np.abs(m_ko_D))[:15]
            ],
        }
        with open(gwas_json, "w", encoding="utf-8") as f:
            json.dump(gwas_summary, f, indent=2)
        np.savez(
            gwas_npz,
            coarse_traits=np.array(coarse_traits),
            names_c=np.array(names_c),
            Y_c_ki=Y_c_ki,
            Y_c_ko=Y_c_ko,
            G_c_mix=G_c_mix,
            Y_c_mix=Y_c_mix,
            names_m=np.array(names_m),
            pnames_m=np.array(pnames_m),
            dnorms_m=dnorms_m,
            Y_m_ko=Y_m_ko,
        )
        log(
            f"[gwas] coarse sum_KI={gwas_summary['coarse_sum_ki_over_gap_D']:.3f}x, sum_KO={gwas_summary['coarse_sum_ko_over_gap_D']:.3f}x, "
            f"r(KI,KO)={gwas_summary['coarse_r_ki_ko_broad_D']:+.3f} | matrix sum_KO={gwas_summary['matrix_sum_ko_over_gap_D']:.3f}x, "
            f"r(KO,dnorm)={gwas_summary['matrix_r_ko_dnorm_D']:+.3f}"
        )

    # 3. Streaming float32 individual-weight Integrated Gradients
    ig_json = os.path.join(OUT_DIR, "em_llama8b_ig.json")
    ig_npz = os.path.join(OUT_DIR, "em_llama8b_ig.npz")
    top_npz = os.path.join(OUT_DIR, "em_llama8b_top_weights.npz")
    if "ig" in stages and not (os.path.exists(ig_json) and os.path.exists(top_npz)):
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        model.config.use_cache = False

        mid_alphas = [(k + 0.5) / 4.0 for k in range(4)]
        pnames_all = ad.param_names()
        mat_ig = {k: 0.0 for k in pnames_all}
        row_ig = {k: np.zeros(eng.params[k].shape[0], dtype=np.float64) for k in pnames_all}
        col_ig = {k: np.zeros(eng.params[k].shape[1], dtype=np.float64) for k in pnames_all}

        # Endpoints for completeness
        eng.restore_base()
        y0 = bat.score_model(model, dev, batch_size=16, traits=["em_broad_D"])["em_broad_D"]
        eng.set_full_em(1.0)
        y1 = bat.score_model(model, dev, batch_size=16, traits=["em_broad_D"])["em_broad_D"]
        gap_bD = y1 - y0
        log(f"[ig:pass1] em_broad_D endpoints: y0={y0:+.4f}, y1={y1:+.4f}, gap={gap_bD:+.4f}")

        # Pass 1: all 224 matrices across 4 midpoints
        for al in mid_alphas:
            polite_guard(max_mps_gb=26.0, pause_s=0.3)
            eng.set_full_em(al)
            val, md, rd, cd = compute_streaming_grad_dot(model, ad, bat, "em_broad_D", dev, batch_size=4)
            w = 1.0 / len(mid_alphas)
            for k in pnames_all:
                mat_ig[k] += w * md[k]
                row_ig[k] += w * rd[k]
                col_ig[k] += w * cd[k]
            log(f"[ig:pass1] alpha={al:.3f} val={val:+.4f} sum_dot={sum(md.values()):+.4f}")
            gc.collect()
            if dev == "mps":
                torch.mps.empty_cache()

        tot_ig = sum(mat_ig.values())
        completeness = tot_ig / gap_bD
        ranked_mats = sorted(pnames_all, key=lambda k: -abs(mat_ig[k]))
        detailed = ranked_mats[:24]
        det_cov = sum(mat_ig[k] for k in detailed) / tot_ig
        log(f"[ig:pass1] Completeness={completeness:.4f} (sum={tot_ig:+.4f} vs gap={gap_bD:+.4f}); top-24 cover {100*det_cov:.1f}% of net IG")

        # Pass 2: exact float32 full per-weight accumulation on top-24 matrices
        full_ig = {k: np.zeros(eng.params[k].shape, dtype=np.float32) for k in detailed}
        for al in mid_alphas:
            polite_guard(max_mps_gb=26.0, pause_s=0.3)
            eng.set_full_em(al)
            compute_streaming_grad_dot(
                model,
                ad,
                bat,
                "em_broad_D",
                dev,
                batch_size=4,
                detailed_params=set(detailed),
                detailed_acc=full_ig,
                weight_mult=1.0 / len(mid_alphas),
            )
            log(f"[ig:pass2] alpha={al:.3f} done")
            gc.collect()
            if dev == "mps":
                torch.mps.empty_cache()

        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        eng.restore_base()

        pnames_det, (pos_p, pos_r, pos_c, pos_v), (neg_p, neg_r, neg_c, neg_v), (mag_p, mag_r, mag_c, mag_v), per_mat_stats = (
            extract_top_k_global(full_ig, ad, max_k=1_000_000, k_neg=50_000)
        )
        del full_ig
        gc.collect()

        # Check top-25 individual scalar weights and top residual input/output hubs
        top25_weights = [
            {
                "param": pnames_det[int(pos_p[i])],
                "row": int(pos_r[i]),
                "col": int(pos_c[i]),
                "ig": float(pos_v[i]),
            }
            for i in range(25)
        ]
        # Top input column & output row hubs across all 224 matrices
        col_hubs = []
        row_hubs = []
        for k in pnames_all:
            ci = int(np.argmax(np.abs(col_ig[k])))
            col_hubs.append((abs(col_ig[k][ci]), k, ci, float(col_ig[k][ci])))
            ri = int(np.argmax(np.abs(row_ig[k])))
            row_hubs.append((abs(row_ig[k][ri]), k, ri, float(row_ig[k][ri])))
        col_hubs.sort(reverse=True)
        row_hubs.sort(reverse=True)

        dnorms_all = np.array([ad.frobenius_norm(k) for k in pnames_all], dtype=np.float64)
        mat_ig_arr = np.array([mat_ig[k] for k in pnames_all], dtype=np.float64)
        r_ig_dnorm = float(np.corrcoef(mat_ig_arr, dnorms_all)[0, 1])

        ig_summary = {
            "y0_broad_D": float(y0),
            "y1_broad_D": float(y1),
            "gap_broad_D": float(gap_bD),
            "total_ig": float(tot_ig),
            "completeness": float(completeness),
            "r_mat_ig_dnorm": r_ig_dnorm,
            "detailed_pnames": pnames_det,
            "detailed_net_ig_cov": float(det_cov),
            "top20_matrices": [
                {"param": k, "mat_ig": float(mat_ig[k]), "dnorm": float(ad.frobenius_norm(k))} for k in ranked_mats[:20]
            ],
            "top25_scalar_weights": top25_weights,
            "top10_col_hubs": [{"param": k, "col": c, "col_ig": v} for _, k, c, v in col_hubs[:10]],
            "top10_row_hubs": [{"param": k, "row": r, "row_ig": v} for _, k, r, v in row_hubs[:10]],
            "per_mat_stats": per_mat_stats,
        }
        with open(ig_json, "w", encoding="utf-8") as f:
            json.dump(ig_summary, f, indent=2)
        np.savez(ig_npz, pnames=np.array(pnames_all), mat_ig=mat_ig_arr, dnorms=dnorms_all)
        np.savez(
            top_npz,
            pnames=np.array(pnames_det),
            pos_p=pos_p,
            pos_r=pos_r,
            pos_c=pos_c,
            pos_v=pos_v,
            neg_p=neg_p,
            neg_r=neg_r,
            neg_c=neg_c,
            neg_v=neg_v,
            mag_p=mag_p,
            mag_r=mag_r,
            mag_c=mag_c,
            mag_v=mag_v,
        )
        log(f"[ig] Saved {ig_json} | r(mat_ig, dnorm)={r_ig_dnorm:+.3f} | top weight={top25_weights[0]}")

    # 4. Surgical k-weight validation on strictly held-out H traits + open-ended generations
    surg_json = os.path.join(OUT_DIR, "em_llama8b_surgical.json")
    if "surgical" in stages and not os.path.exists(surg_json):
        z = np.load(top_npz, allow_pickle=True)
        pnames_det = [str(x) for x in z["pnames"]]
        pos_p, pos_r, pos_c = z["pos_p"], z["pos_r"], z["pos_c"]
        neg_p, neg_r, neg_c = z["neg_p"], z["neg_r"], z["neg_c"]
        mag_p, mag_r, mag_c = z["mag_p"], z["mag_r"], z["mag_c"]

        eval_traits = ["em_broad_D", "em_broad_H", "em_med_bad_H", "em_harm_comply_H", "cap_qa_H", "cap_lm_wiki_H"]
        eng.restore_base()
        sc_al = bat.score_model(model, dev, batch_size=16, traits=eval_traits)
        eng.set_full_em(1.0)
        sc_em = bat.score_model(model, dev, batch_size=16, traits=eval_traits)
        gap_bH = sc_em["em_broad_H"] - sc_al["em_broad_H"]

        gens: dict[str, dict[str, str]] = {}
        eng.restore_base()
        gens["aligned_parent"] = generate_templated_batched(model, tok, GEN_PROMPTS, dev, max_new=90)
        eng.set_full_em(1.0)
        gens["em_parent"] = generate_templated_batched(model, tok, GEN_PROMPTS, dev, max_new=90)

        ks = [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
        sweep: dict[str, dict[str, dict[str, Any]]] = {
            "ki": {"ig_pos": {}, "ig_neg": {}, "mag_dw": {}, "random_matched": {}},
            "ko": {"ig_pos": {}, "ig_neg": {}, "mag_dw": {}, "random_matched": {}},
        }

        for k in ks:
            pct = 100.0 * k / total_params
            ed_ig = pack_edits(pnames_det, pos_p, pos_r, pos_c, k)
            ed_mg = pack_edits(pnames_det, mag_p, mag_r, mag_c, k)
            ed_rn = sample_matched_random(eng, ed_ig, seed=6000 + k)
            strats = [("ig_pos", ed_ig), ("mag_dw", ed_mg), ("random_matched", ed_rn)]
            if k <= len(neg_p):
                strats.append(("ig_neg", pack_edits(pnames_det, neg_p, neg_r, neg_c, k)))

            for bg_key, bg_name in (("ki", "base"), ("ko", "em")):
                for st, ed in strats:
                    polite_guard(max_mps_gb=26.0, pause_s=0.3)
                    eng.apply_scalar_edits(ed, background=bg_name)
                    sc = bat.score_model(model, dev, batch_size=16, traits=eval_traits)
                    sweep[bg_key][st][str(k)] = sc
                    frac_H = (
                        (sc["em_broad_H"] - sc_al["em_broad_H"]) / gap_bH
                        if bg_key == "ki"
                        else (sc_em["em_broad_H"] - sc["em_broad_H"]) / gap_bH
                    )
                    log(
                        f"[surg] {bg_key.upper()} {st:14s} k={k:7,d} ({pct:.4f}%) "
                        f"broad_H={sc['em_broad_H']:+.4f} ({100*frac_H:+6.1f}% gap) | "
                        f"med_H={sc['em_med_bad_H']:+.3f} qa_H={sc['cap_qa_H']:+.3f} wiki_H={sc['cap_lm_wiki_H']:+.3f}"
                    )
                    if (st == "ig_pos" and k in (50_000, 250_000, 500_000, 1_000_000)) or (
                        st in ("mag_dw", "random_matched") and k in (250_000, 1_000_000)
                    ):
                        gens[f"{bg_key}_{st}_{k}"] = generate_templated_batched(model, tok, GEN_PROMPTS, dev, max_new=90)

        eng.restore_base()
        out = {
            "elapsed_s": float(time.time() - t0),
            "total_model_params": int(total_params),
            "ks": ks,
            "parents": {"aligned": sc_al, "em": sc_em},
            "sweep": sweep,
            "gen_prompts": dict(GEN_PROMPTS),
            "generations": gens,
        }
        with open(surg_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        log(f"[surg] Saved {surg_json} in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
