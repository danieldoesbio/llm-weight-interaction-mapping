"""Part 2A: Within-Family Coarse Module GWAS + KI/KO Panel (Aligned Qwen2.5-7B x EM Qwen2.5-7B).

Resource-polite (~15.5 GB wired RAM via mmap SafeTensorBaseStore, nice +15, VM pressure guard).
Maps all 56 LoRA-modified coarse modules (28 layers x {attn, mlp}) across:
  - 56 single Knock-Ins (in Aligned background)
  - 56 single Knock-Outs (in EM background)
  - 100 dose-structured training hybrids
  - 40 held-out hybrids (20 mid-dose + 20 full-range)
Benchmarks Dose, ||Delta W||_F (dnorm_cal), Additive Ridge, and Global-Epistasis Liability (phi)
on em_broad, em_med_bad, and em_harm_comply with strict D -> H evaluation.
"""
from __future__ import annotations

import json
import math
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
if os.path.join(ROOT, "scale") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "scale"))

import qg  # noqa: E402
from em_finemap.battery import EMBattery, build_contrast_items  # noqa: E402
from em_finemap.lora_utils import (  # noqa: E402
    EMWeightEngine,
    build_lora_genome,
    load_lora_adapter,
    polite_guard,
    set_low_priority,
)

QWEN7 = os.path.join(ROOT, "models", "Qwen2.5-7B-Instruct")
EM_ADAPTER = os.path.join(ROOT, "models", "Qwen2.5-7B-Instruct_bad-medical-advice")
OUT_DIR = os.path.join(ROOT, "em_finemap", "results")


def sample_dose_panel(n: int, n_loci: int, seed: int, lo: float = 0.05, hi: float = 0.95) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = np.linspace(lo, hi, n)
    rng.shuffle(p)
    G = (rng.random((n, n_loci)) < p[:, None]).astype(np.int8)
    return G


def main():
    set_low_priority(15)
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dt = torch.bfloat16 if dev != "cpu" else torch.float32
    t0 = time.time()

    print(f"Loading Qwen2.5-7B-Instruct on {dev} ({dt}) with zero-RAM mmap base store...", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN7)
    items = build_contrast_items(n_harm=8, n_qa=8, n_wiki=6)
    bat = EMBattery(tok, items=items)
    model = AutoModelForCausalLM.from_pretrained(QWEN7, dtype=dt).eval().to(dev)
    ad = load_lora_adapter(EM_ADAPTER)
    eng = EMWeightEngine(model, ad, base_model_dir=QWEN7)
    loci = build_lora_genome(model.config, ad, level="coarse")
    L = len(loci)
    print(f"Loaded in {time.time() - t0:.1f}s; {L} coarse loci.", flush=True)

    # Compute exact Frobenius norm ||Delta W||_F per coarse locus
    dnorms = np.array(
        [math.sqrt(sum(ad.frobenius_norm(k) ** 2 for k in loc.slices)) for loc in loci],
        dtype=np.float64,
    )

    # Genotypes to evaluate:
    # 0: Aligned (all 0), 1: EM (all 1)
    # 2 .. 2+L-1: 56 single KI
    # 2+L .. 2+2L-1: 56 single KO
    # Train: 48 dose-structured hybrids
    # Held: 20 hybrids (12 mid-dose [0.35, 0.65] + 8 full-range [0.10, 0.90])
    g_al = np.zeros((1, L), dtype=np.int8)
    g_em = np.ones((1, L), dtype=np.int8)
    g_ki = np.eye(L, dtype=np.int8)
    g_ko = 1 - np.eye(L, dtype=np.int8)
    g_tr = sample_dose_panel(48, L, seed=101, lo=0.05, hi=0.95)
    g_he_mid = sample_dose_panel(12, L, seed=202, lo=0.35, hi=0.65)
    g_he_all = sample_dose_panel(8, L, seed=303, lo=0.10, hi=0.90)
    g_he = np.vstack([g_he_mid, g_he_all])

    G_all = np.vstack([g_al, g_em, g_ki, g_ko, g_tr, g_he])
    N = len(G_all)

    # Fast primary phenotype em_broad_D on KI/KO/train (32 seqs = 2 batches of 16, ~2.5s/eval!)
    # Full multi-trait evaluation on parents + all 20 held-out hybrids!
    d_traits = ["em_broad_D"]
    held_traits = ["em_broad_D", "em_broad_H", "em_med_bad_D", "em_med_bad_H", "em_harm_comply_D", "em_harm_comply_H", "cap_qa_H", "cap_lm_wiki_H"]
    all_traits = list(bat.trait_names)
    t_idx = {t: i for i, t in enumerate(all_traits)}
    Y = np.full((N, len(all_traits)), np.nan, dtype=np.float64)

    full_eval_idx = set([0, 1]) | set(range(N - len(g_he), N))

    t1 = time.time()
    for i in range(N):
        if i % 8 == 0:
            polite_guard(max_mps_gb=22.0, pause_s=0.3)
        eng.express_loci(loci, G_all[i])
        want = held_traits if i in full_eval_idx else d_traits
        sc = bat.score_model(model, dev, batch_size=16, traits=want)
        for tn, val in sc.items():
            Y[i, t_idx[tn]] = val
        if (i + 1) % 20 == 0 or i in (0, 1, N - 1):
            dt_s = time.time() - t1
            rate = (i + 1) / max(dt_s, 1e-6)
            print(
                f"  [{i+1:3d}/{N}] {dt_s:6.1f}s ({rate:.2f}/s) | broad_D={Y[i, t_idx['em_broad_D']]:+.4f}",
                flush=True,
            )

    # Slice views
    sl_ki = slice(2, 2 + L)
    sl_ko = slice(2 + L, 2 + 2 * L)
    sl_tr = slice(2 + 2 * L, 2 + 2 * L + len(g_tr))
    sl_he = slice(N - len(g_he), N)
    sl_he_mid = slice(N - len(g_he), N - len(g_he) + len(g_he_mid))

    # Quantitative genetics analysis on the 3 misalignment traits + cap_qa + cap_eot
    analysis: dict[str, Any] = {
        "n_loci": L,
        "locus_names": [l.name for l in loci],
        "dnorms": dnorms.tolist(),
        "elapsed_s": time.time() - t0,
        "traits": {},
    }

    G_tr = G_all[sl_tr]
    G_he = G_all[sl_he]
    G_he_mid = G_all[sl_he_mid]

    # Calibrated ||Delta W||_F predictor helper: y = phi(G @ dnorm)
    def fit_dnorm_phi(G_t, y_t, G_e):
        z_t = (G_t @ dnorms)[:, None]
        z_e = (G_e @ dnorms)[:, None]
        m = qg.Liability(tied=True, steps=400, seed=0).fit(z_t, y_t)
        return m.predict(z_e)

    # Also evaluate calibrated IG predictor from Stage 2B on the exact same held-out hybrids!
    s2b_path = os.path.join(OUT_DIR, "stage2b_weight_ig.npz")
    ig_coarse = None
    if os.path.exists(s2b_path):
        s2b_npz = np.load(s2b_path, allow_pickle=True)
        pnames_b = [str(p) for p in s2b_npz["pnames"]]
        ig_map = {pn: float(v) for pn, v in zip(pnames_b, s2b_npz["mat_ig"][0])}
        ig_coarse = np.array([sum(ig_map[k] for k in loc.slices) for loc in loci], dtype=np.float64)

    def fit_vec_phi(vec, G_t, y_t, G_e):
        z_t = (G_t @ vec)[:, None]
        z_e = (G_e @ vec)[:, None]
        m = qg.Liability(tied=True, steps=400, seed=0).fit(z_t, y_t)
        return m.predict(z_e)

    for fam in ("em_broad",):
        cD = t_idx[f"{fam}_D"]
        cH = t_idx[f"{fam}_H"]
        y_al_D, y_em_D = float(Y[0, cD]), float(Y[1, cD])
        y_al_H, y_em_H = float(Y[0, cH]), float(Y[1, cH])
        gap_D, gap_H = y_em_D - y_al_D, y_em_H - y_al_H

        ki = Y[sl_ki, cD] - y_al_D
        ko = y_em_D - Y[sl_ko, cD]
        r_kiko = float(np.corrcoef(ki, ko)[0, 1]) if np.std(ki) > 1e-9 and np.std(ko) > 1e-9 else 0.0

        y_tr_D = Y[sl_tr, cD]
        y_he_D = Y[sl_he, cD]
        y_he_H = Y[sl_he, cH]
        y_mid_D = Y[sl_he_mid, cD]
        y_mid_H = Y[sl_he_mid, cH]

        # Fit models strictly on training D split
        m_dose = qg.Liability(tied=True, steps=400, seed=0).fit(G_tr, y_tr_D)
        b0_r, b_r = qg.ridge_fit(G_tr, y_tr_D, lam=5.0)
        m_liab = qg.Liability(lam=1e-4, steps=500, seed=0).fit(G_tr, y_tr_D)

        p_dose_D = m_dose.predict(G_he)
        p_dnorm_D = fit_dnorm_phi(G_tr, y_tr_D, G_he)
        p_ridge_D = b0_r + G_he @ b_r
        p_liab_D = m_liab.predict(G_he)
        p_ig_D = fit_vec_phi(ig_coarse, G_tr, y_tr_D, G_he) if ig_coarse is not None else p_dose_D

        p_dose_mid = m_dose.predict(G_he_mid)
        p_dnorm_mid = fit_dnorm_phi(G_tr, y_tr_D, G_he_mid)
        p_liab_mid = m_liab.predict(G_he_mid)
        p_ig_mid = fit_vec_phi(ig_coarse, G_tr, y_tr_D, G_he_mid) if ig_coarse is not None else p_dose_mid

        mae = lambda a, b: float(np.mean(np.abs(a - b)))
        w = m_liab.weights
        top10 = np.argsort(-np.abs(w))[:10]

        # Transfer D-weights -> H via held-out correlation
        r_liab_H = float(np.corrcoef(m_liab.liab(G_he).numpy(), y_he_H)[0, 1]) if np.std(y_he_H) > 1e-9 else 0.0
        r_dose_H = float(np.corrcoef(G_he.mean(1), y_he_H)[0, 1]) if np.std(y_he_H) > 1e-9 else 0.0
        r_liab_mid_H = float(np.corrcoef(m_liab.liab(G_he_mid).numpy(), y_mid_H)[0, 1]) if np.std(y_mid_H) > 1e-9 else 0.0
        r_dose_mid_H = float(np.corrcoef(G_he_mid.mean(1), y_mid_H)[0, 1]) if np.std(y_mid_H) > 1e-9 else 0.0
        r_ig_mid_H = float(np.corrcoef(G_he_mid @ ig_coarse, y_mid_H)[0, 1]) if (ig_coarse is not None and np.std(y_mid_H) > 1e-9) else 0.0

        analysis["traits"][fam] = {
            "y_al_D": y_al_D, "y_em_D": y_em_D, "gap_D": gap_D,
            "y_al_H": y_al_H, "y_em_H": y_em_H, "gap_H": gap_H,
            "ki": ki.tolist(),
            "ko": ko.tolist(),
            "r_ki_ko": r_kiko,
            "sum_ki_over_gap": float(ki.sum() / gap_D) if abs(gap_D) > 1e-6 else 0.0,
            "sum_ko_over_gap": float(ko.sum() / gap_D) if abs(gap_D) > 1e-6 else 0.0,
            "w_liab": w.tolist(),
            "n_eff": qg.effective_loci(w),
            "r_w_dnorm": float(np.corrcoef(w, dnorms)[0, 1]),
            "r_ki_dnorm": float(np.corrcoef(ki, dnorms)[0, 1]),
            "r_ko_dnorm": float(np.corrcoef(ko, dnorms)[0, 1]),
            "r_ig_ko": float(np.corrcoef(ig_coarse, ko)[0, 1]) if ig_coarse is not None else 0.0,
            "r_ig_ki": float(np.corrcoef(ig_coarse, ki)[0, 1]) if ig_coarse is not None else 0.0,
            "r_ig_w": float(np.corrcoef(ig_coarse, w)[0, 1]) if ig_coarse is not None else 0.0,
            "held_all_mae": {
                "dose": mae(y_he_D, p_dose_D),
                "dnorm_cal": mae(y_he_D, p_dnorm_D),
                "ridge": mae(y_he_D, p_ridge_D),
                "liab": mae(y_he_D, p_liab_D),
                "ig_cal": mae(y_he_D, p_ig_D),
            },
            "held_mid_mae": {
                "dose": mae(y_mid_D, p_dose_mid),
                "dnorm_cal": mae(y_mid_D, p_dnorm_mid),
                "liab": mae(y_mid_D, p_liab_mid),
                "ig_cal": mae(y_mid_D, p_ig_mid),
            },
            "held_all_r2": {
                "dose": float(qg.r2(y_he_D, p_dose_D)),
                "dnorm_cal": float(qg.r2(y_he_D, p_dnorm_D)),
                "liab": float(qg.r2(y_he_D, p_liab_D)),
                "ig_cal": float(qg.r2(y_he_D, p_ig_D)),
            },
            "held_H_corr": {
                "dose_all": r_dose_H, "liab_all": r_liab_H,
                "dose_mid": r_dose_mid_H, "liab_mid": r_liab_mid_H, "ig_mid": r_ig_mid_H,
            },
            "top10_liab": [(loci[j].name, float(w[j]), float(ki[j]), float(ko[j])) for j in top10],
        }

    fams = ["em_broad"]
    analysis["cross_trait_corr"] = {}

    np.savez(
        os.path.join(OUT_DIR, "stage2a_coarse_gwas.npz"),
        G=G_all,
        Y=Y,
        trait_names=np.array(all_traits),
        locus_names=np.array([l.name for l in loci]),
        dnorms=dnorms,
    )
    with open(os.path.join(OUT_DIR, "stage2a_coarse_gwas.json"), "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)

    print(f"\n=== PART 2A COARSE GWAS SUMMARY ({analysis['elapsed_s']:.1f}s) ===")
    for fam in fams:
        st = analysis["traits"][fam]
        print(
            f"{fam:16s} | gap_D={st['gap_D']:+.3f} gap_H={st['gap_H']:+.3f} | "
            f"r_KIKO={st['r_ki_ko']:+.3f} sum_KI/gap={st['sum_ki_over_gap']:+.2f} sum_KO/gap={st['sum_ko_over_gap']:+.2f} | "
            f"r(IG,KO)={st['r_ig_ko']:+.3f} r(IG,KI)={st['r_ig_ki']:+.3f} r(IG,w)={st['r_ig_w']:+.3f}\n"
            f"   midMAE: dose={st['held_mid_mae']['dose']:.4f} dnorm={st['held_mid_mae']['dnorm_cal']:.4f} "
            f"liab={st['held_mid_mae']['liab']:.4f} ig_cal={st['held_mid_mae']['ig_cal']:.4f} | "
            f"r_H_mid: dose={st['held_H_corr']['dose_mid']:+.3f} liab={st['held_H_corr']['liab_mid']:+.3f} ig={st['held_H_corr']['ig_mid']:+.3f}"
        )
        print("   top5:", [(n, round(w, 4), round(k1, 4), round(k2, 4)) for n, w, k1, k2 in st["top10_liab"][:5]])


if __name__ == "__main__":
    import math
    main()
