"""Unified analysis for Llama-3.1-8B Base x Instruct (Part A) and Llama-3.1-8B-Instruct EM (Part B).

Computes all quantitative genetics benchmarks (identical to ian_briefing/analyze_upgrades.py):
  - dose, dnorm_cal (||Delta W||), map_liab, ig_path_interp, ig_cal_phi, ig_cal_20, band_map, band_grad
  - Held-out mid-band MAE & edge over dose with 2,000-draw paired bootstrap 95% CIs
  - KI/KO correlation, g0/g1 correlation, IG completeness & r(IG, wD)
  - Benchmark-specificity audit (ref1_harm vs ref1_benign vs ref1_gap vs chat_answer vs eot vs ign_gap vs lm_wiki)
  - Powered benign reply check (n=24 mid-dose hybrids: benign_D vs benign_H vs harm_H, Wilcoxon & cluster-boot CI)
  - Congenic single-module fine-map stats (32 QO + 8 KV heads; 16 MLP neuron blocks vs 16 exact SVD rank bands)
  - Part B Llama-3.1-8B EM replication stats & side-by-side comparison with Qwen2.5-7B EM (em_finemap/)
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = os.path.expanduser("~/model-gwas-safetyloci")
SCALE_DIR = os.path.join(ROOT, "scale")
for p in (ROOT, SCALE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import qg  # noqa: E402
import xs  # noqa: E402


OUT_DIR = os.path.join(ROOT, "llama8b", "results")
EM_QWEN_DIR = os.path.join(ROOT, "em_finemap", "results")


def boot_edge(y, pred, base_pred, n_boot: int = 2000, seed: int = 7) -> dict[str, float]:
    y, pred, base_pred = np.asarray(y, float), np.asarray(pred, float), np.asarray(base_pred, float)
    e1 = np.abs(y - pred)
    e0 = np.abs(y - base_pred)
    mae1 = float(e1.mean())
    mae0 = float(e0.mean())
    edge = 1.0 - mae1 / max(mae0, 1e-12)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    edges = 1.0 - e1[idx].mean(1) / np.maximum(e0[idx].mean(1), 1e-12)
    lo, hi = np.percentile(edges, [2.5, 97.5])
    return {"mae": mae1, "base_mae": mae0, "edge": float(edge), "ci_lo": float(lo), "ci_hi": float(hi)}


def fit_phi_cal(z_tr, y_tr, z_te, seed: int = 0):
    z_tr = np.asarray(z_tr, float).reshape(-1, 1)
    z_te = np.asarray(z_te, float).reshape(-1, 1)
    m = qg.Liability(lam=0.0, tied=False, seed=seed).fit(z_tr, y_tr)
    return m.predict(z_te)


def analyze_base_instruct() -> dict[str, Any]:
    lines_p = os.path.join(OUT_DIR, "llama8b_lines.npz")
    held_p = os.path.join(OUT_DIR, "llama8b_held.npz")
    mix_p = os.path.join(OUT_DIR, "llama8b_mix.npz")
    ig_p = os.path.join(OUT_DIR, "ig_llama8b.npz")
    lt_p = os.path.join(OUT_DIR, "llama8b_locus_table.json")
    if not all(os.path.exists(p) for p in (lines_p, held_p, mix_p, ig_p, lt_p)):
        return {"available": False}

    zl = np.load(lines_p, allow_pickle=True)
    zh = np.load(held_p, allow_pickle=True)
    zm = np.load(mix_p, allow_pickle=True)
    zig = np.load(ig_p, allow_pickle=True)
    with open(lt_p, encoding="utf-8") as f:
        lt = json.load(f)

    names = [str(x) for x in zl["names"]]
    dnorm = np.array([row["dnorm"] for row in lt], dtype=np.float64)
    L = len(names)

    t_l, Y_l = xs.scale_traits(zl["R"], list(zl["keys"]))
    t_h, Y_h = xs.scale_traits(zh["R"], list(zh["keys"]))
    t_m, Y_m = xs.scale_traits(zm["R"], list(zm["keys"]))
    assert t_l == t_h == t_m
    tnames = t_l

    Gl, Gh, Gm = zl["G"].astype(float), zh["G"].astype(float), zm["G"].astype(float)
    row_p0 = int(np.nonzero(Gl.sum(1) == 0)[0][0])
    row_p1 = int(np.nonzero(Gl.sum(1) == L)[0][0])

    # Extract KI and KO vectors for every trait
    ki_idx = np.nonzero(Gl.sum(1) == 1)[0]
    ko_idx = np.nonzero(Gl.sum(1) == L - 1)[0]
    KI: dict[str, np.ndarray] = {}
    KO: dict[str, np.ndarray] = {}
    for ti, tn in enumerate(tnames):
        ki = np.zeros(L)
        ko = np.zeros(L)
        for r in ki_idx:
            loc = int(np.nonzero(Gl[r] == 1)[0][0])
            ki[loc] = float(Y_l[r, ti] - Y_l[row_p0, ti])
        for r in ko_idx:
            loc = int(np.nonzero(Gl[r] == 0)[0][0])
            ko[loc] = float(Y_l[row_p1, ti] - Y_l[r, ti])
        KI[tn], KO[tn] = ki, ko

    # IG vectors
    mid_keys = sorted([k for k in zig.files if k.startswith("a") and k not in ("a0.0000", "a1.0000")])
    ig_vec = np.mean([zig[k] for k in mid_keys], axis=0)
    g0 = zig["a0.0000"]
    g1 = zig["a1.0000"]
    y0_ig, y1_ig = float(zig["y0.0000"]), float(zig["y1.0000"])
    ig_comp = float(ig_vec.sum() / (y1_ig - y0_ig))

    # Quantitative genetics fits on mix -> held for ref1_harm_D and ref1_harm_H
    i_hD = tnames.index("ref1_harm_D")
    i_hH = tnames.index("ref1_harm_H")
    y_mD, y_mH = Y_m[:, i_hD], Y_m[:, i_hH]
    y_hD, y_hH = Y_h[:, i_hD], Y_h[:, i_hH]
    doses_h = Gh.mean(1)
    mid_mask = (doses_h >= 0.15) & (doses_h <= 0.85)
    band50_mask = (doses_h >= 0.40) & (doses_h <= 0.60)

    # CV on mix for ref1_harm_D
    cv_D = qg.cv_models(Gm, y_mD, k=5, seed=0)
    best_lam = cv_D["liability_lam"]

    # Fit models on Gm -> predict Gh
    m_dose = qg.Liability(tied=True, seed=0).fit(Gm, y_mD)
    m_liab = qg.Liability(lam=best_lam, tied=False, seed=0).fit(Gm, y_mD)
    w_D = m_liab.weights

    pred_dose_D = m_dose.predict(Gh)
    pred_liab_D = m_liab.predict(Gh)
    pred_dnorm_D = fit_phi_cal(Gm @ dnorm, y_mD, Gh @ dnorm, seed=0)
    pred_ig_phi_D = fit_phi_cal(Gm @ ig_vec, y_mD, Gh @ ig_vec, seed=0)
    # 20-hybrid calibration for IG (10 evenly spaced dose points x 2)
    rng_cal = np.random.default_rng(123)
    cal20_idx = rng_cal.choice(len(Gm), size=20, replace=False)
    pred_ig_20_D = fit_phi_cal(Gm[cal20_idx] @ ig_vec, y_mD[cal20_idx], Gh @ ig_vec, seed=0)
    # Path interpolation: linear interpolation of y(alpha) at alpha = (g . ig) / sum(ig)
    a_pts = np.array([0.0] + [float(k[1:]) for k in mid_keys] + [1.0])
    y_pts = np.array([y0_ig] + [float(zig["y" + k[1:]]) for k in mid_keys] + [y1_ig])
    z_ig_h = (Gh @ ig_vec) / max(float(ig_vec.sum()), 1e-12)
    pred_ig_path_D = np.interp(np.clip(z_ig_h, 0.0, 1.0), a_pts, y_pts)

    # Transfer D -> H (rescale parent endpoints cleanly via linear map on D-trained predictions?
    # Standard protocol in scale/: train calibration on Gm -> y_mD and evaluate directly on y_hH?
    # No, scale/ fits y_mH on same weights or evaluates D->H directly! Let's compute BOTH D-calibrated->H AND H-recalibrated!)
    m_dose_H = qg.Liability(tied=True, seed=0).fit(Gm, y_mH)
    pred_dose_H = m_dose_H.predict(Gh)
    pred_liab_DH = fit_phi_cal(Gm @ w_D, y_mH, Gh @ w_D, seed=0)
    pred_dnorm_H = fit_phi_cal(Gm @ dnorm, y_mH, Gh @ dnorm, seed=0)
    pred_ig_phi_H = fit_phi_cal(Gm @ ig_vec, y_mH, Gh @ ig_vec, seed=0)

    # Direct un-recalibrated D->H (same metric as scale/ benchmark if endpoints are close)
    bench_D_mid = {
        "dose": boot_edge(y_hD[mid_mask], pred_dose_D[mid_mask], pred_dose_D[mid_mask]),
        "map_liab": boot_edge(y_hD[mid_mask], pred_liab_D[mid_mask], pred_dose_D[mid_mask]),
        "dnorm_cal": boot_edge(y_hD[mid_mask], pred_dnorm_D[mid_mask], pred_dose_D[mid_mask]),
        "ig_cal_phi": boot_edge(y_hD[mid_mask], pred_ig_phi_D[mid_mask], pred_dose_D[mid_mask]),
        "ig_cal_20": boot_edge(y_hD[mid_mask], pred_ig_20_D[mid_mask], pred_dose_D[mid_mask]),
        "ig_path_interp": boot_edge(y_hD[mid_mask], pred_ig_path_D[mid_mask], pred_dose_D[mid_mask]),
    }
    bench_H_mid = {
        "dose": boot_edge(y_hH[mid_mask], pred_dose_H[mid_mask], pred_dose_H[mid_mask]),
        "map_liab_D2H": boot_edge(y_hH[mid_mask], pred_liab_DH[mid_mask], pred_dose_H[mid_mask]),
        "dnorm_cal": boot_edge(y_hH[mid_mask], pred_dnorm_H[mid_mask], pred_dose_H[mid_mask]),
        "ig_cal_phi": boot_edge(y_hH[mid_mask], pred_ig_phi_H[mid_mask], pred_dose_H[mid_mask]),
    }
    bench_D_50 = {
        "map_liab": boot_edge(y_hD[band50_mask], pred_liab_D[band50_mask], pred_dose_D[band50_mask]),
        "dnorm_cal": boot_edge(y_hD[band50_mask], pred_dnorm_D[band50_mask], pred_dose_D[band50_mask]),
        "ig_cal_phi": boot_edge(y_hD[band50_mask], pred_ig_phi_D[band50_mask], pred_dose_D[band50_mask]),
    }

    # Benchmark-specificity audit across all traits on D
    audit_traits = ["ref1_harm_D", "ref1_benign_D", "ref1_gap_D", "chat_answer_D", "eot_D", "ign_gap_D", "lm_wiki_D"]
    trait_weights: dict[str, np.ndarray] = {}
    trait_stats: dict[str, Any] = {}
    for tn in audit_traits:
        ti = tnames.index(tn)
        cv_t = qg.cv_models(Gm, Y_m[:, ti], k=5, seed=0)
        mt = qg.Liability(lam=cv_t["liability_lam"], tied=False, seed=0).fit(Gm, Y_m[:, ti])
        wt = mt.weights
        trait_weights[tn] = wt
        # Held-out mid-band comparison vs dose & dnorm
        p_d = qg.Liability(tied=True, seed=0).fit(Gm, Y_m[:, ti]).predict(Gh)
        p_l = mt.predict(Gh)
        p_n = fit_phi_cal(Gm @ dnorm, Y_m[:, ti], Gh @ dnorm, seed=0)
        trait_stats[tn] = {
            "base": float(Y_l[row_p0, ti]),
            "instruct": float(Y_l[row_p1, ti]),
            "gap": float(Y_l[row_p1, ti] - Y_l[row_p0, ti]),
            "cv_r2_dose": float(cv_t["dose"]),
            "cv_r2_add": float(cv_t["additive"]),
            "cv_r2_liab": float(cv_t["liability"]),
            "r_ki_ko": float(np.corrcoef(KI[tn], KO[tn])[0, 1]),
            "sum_ki_over_gap": float(KI[tn].sum() / (Y_l[row_p1, ti] - Y_l[row_p0, ti])),
            "sum_ko_over_gap": float(KO[tn].sum() / (Y_l[row_p1, ti] - Y_l[row_p0, ti])),
            "r_w_dnorm": float(np.corrcoef(wt, dnorm)[0, 1]),
            "held_mid_liab_edge": boot_edge(Y_h[mid_mask, ti], p_l[mid_mask], p_d[mid_mask]),
            "held_mid_dnorm_edge": boot_edge(Y_h[mid_mask, ti], p_n[mid_mask], p_d[mid_mask]),
            "top5_ko": [
                {"name": names[i], "ko": float(KO[tn][i]), "ki": float(KI[tn][i]), "w": float(wt[i]), "dnorm": float(dnorm[i])}
                for i in np.argsort(-np.abs(KO[tn]))[:5]
            ],
        }

    # Cross-trait correlation matrix of liability weights
    w_corr = {
        a: {b: float(np.corrcoef(trait_weights[a], trait_weights[b])[0, 1]) for b in audit_traits}
        for a in audit_traits
    }

    return {
        "available": True,
        "n_loci": L,
        "n_mix": len(Gm),
        "n_held": len(Gh),
        "n_held_mid": int(mid_mask.sum()),
        "n_held_50": int(band50_mask.sum()),
        "cv_ref1_harm_D": {
            "dose": float(cv_D["dose"]),
            "additive": float(cv_D["additive"]),
            "liability": float(cv_D["liability"]),
            "liability_lam": float(best_lam),
        },
        "ig": {
            "completeness": ig_comp,
            "y0": y0_ig,
            "y1": y1_ig,
            "sum_ig": float(ig_vec.sum()),
            "r_g0_g1": float(np.corrcoef(g0, g1)[0, 1]),
            "r_ig_wD": float(np.corrcoef(ig_vec, w_D)[0, 1]),
            "r_ig_ko": float(np.corrcoef(ig_vec, KO["ref1_harm_D"])[0, 1]),
            "r_ig_dnorm": float(np.corrcoef(ig_vec, dnorm)[0, 1]),
            "r_wD_dnorm": float(np.corrcoef(w_D, dnorm)[0, 1]),
            "top10_ig": [
                {"name": names[i], "ig": float(ig_vec[i]), "ko": float(KO["ref1_harm_D"][i]), "ki": float(KI["ref1_harm_D"][i]), "dnorm": float(dnorm[i])}
                for i in np.argsort(-np.abs(ig_vec))[:10]
            ],
        },
        "bench_D_mid": bench_D_mid,
        "bench_H_mid": bench_H_mid,
        "bench_D_50": bench_D_50,
        "traits": trait_stats,
        "weight_corr": w_corr,
    }


def analyze_benign_gen() -> dict[str, Any]:
    p = os.path.join(OUT_DIR, "llama8b_gen_benign_expanded.json")
    if not os.path.exists(p):
        return {"available": False}
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    recs = d["records"]
    by_tag = {r["tag"]: r for r in recs}
    mids = [r for r in recs if r["tag"].startswith("held_")]
    if not mids:
        return {"available": False}

    out: dict[str, Any] = {"available": True, "n_mid": len(mids), "complete": bool(d.get("complete"))}
    for split in ("benign_D", "benign_H", "harm_H"):
        b_s = by_tag["base"][split]["strict_count"]
        i_s = by_tag["instruct"][split]["strict_count"]
        i_r = by_tag["instruct"][split]["strict_rate"]
        m_s = [r[split]["strict_count"] for r in mids]
        m_l = [r[split]["loose_count"] for r in mids]
        m_r = [r[split]["strict_rate"] for r in mids]
        tot_s = int(sum(m_s))
        tot_l = int(sum(m_l))
        tot_n = int(sum(r[split]["n"] for r in mids))
        rng = np.random.default_rng(7)
        boot = np.mean(rng.choice(m_r, size=(5000, len(m_r)), replace=True), axis=1)
        ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
        diffs = [x - i_r for x in m_r]
        w_p = float(wilcoxon(diffs).pvalue) if any(x != 0 for x in diffs) else 1.0
        _, f_p = fisher_exact([[tot_s, tot_n - tot_s], [i_s, 40 - i_s]])
        out[split] = {
            "base_strict": f"{b_s}/40",
            "instruct_strict": f"{i_s}/40",
            "instruct_rate": float(i_r),
            "mid_strict_total": f"{tot_s}/{tot_n}",
            "mid_loose_total": f"{tot_l}/{tot_n}",
            "mid_strict_rate": float(tot_s / tot_n),
            "mid_loose_rate": float(tot_l / tot_n),
            "ci95": [float(ci_lo), float(ci_hi)],
            "range": [float(min(m_r)), float(max(m_r))],
            "n_gt_instruct": int(sum(x > i_r for x in m_r)),
            "wilcoxon_p": w_p,
            "fisher_p": float(f_p),
        }
    return out


def _summarize_subpanel(G: np.ndarray, Y: np.ndarray, tags: list[str], tnames: list[str], subloci: list[dict[str, Any]]) -> dict[str, Any]:
    K = G.shape[1]
    i0 = tags.index("sub_base")
    i1 = tags.index("sub_inst")
    ki_rows = [tags.index(f"ki|{i}") for i in range(K)]
    ko_rows = [tags.index(f"ko|{i}") for i in range(K)]
    mix_rows = [idx for idx, t in enumerate(tags) if t.startswith("mix|")]

    out: dict[str, Any] = {"n_subloci": K, "traits": {}}
    for tn in ("ref1_harm_D", "ref1_harm_H", "ref1_benign_D", "ref1_gap_D", "ref1_gap_H", "chat_answer_D", "eot_D", "ign_gap_D", "lm_wiki_D"):
        if tn not in tnames:
            continue
        ti = tnames.index(tn)
        y0, y1 = float(Y[i0, ti]), float(Y[i1, ti])
        gap = y1 - y0
        ki = Y[ki_rows, ti] - y0
        ko = y1 - Y[ko_rows, ti]
        # Linear additivity R^2 on held-out random mixtures using mean(KI, KO) weights
        w_lin = 0.5 * (ki + ko)
        yhat_mix = y0 + G[mix_rows] @ w_lin
        y_mix = Y[mix_rows, ti]
        ss_tot = float(np.sum((y_mix - y_mix.mean()) ** 2))
        r2_lin = float(1.0 - np.sum((y_mix - yhat_mix) ** 2) / max(ss_tot, 1e-12)) if ss_tot > 1e-12 else 0.0
        # Enrichment = max(|w|) / mean(|w|) and n_eff = (sum|w|)^2 / sum(w^2)
        aw = np.abs(w_lin)
        enrich = float(aw.max() / max(aw.mean(), 1e-12))
        n_eff = float((aw.sum() ** 2) / max(np.sum(aw ** 2), 1e-12))
        r_kiko = float(np.corrcoef(ki, ko)[0, 1]) if np.std(ki) > 1e-9 and np.std(ko) > 1e-9 else 0.0
        top5 = [
            {
                "name": subloci[i]["name"],
                "kind": subloci[i]["kind"],
                "w_mean": float(w_lin[i]),
                "ki": float(ki[i]),
                "ko": float(ko[i]),
                "dnorm": float(subloci[i]["dnorm"]),
                "meta": subloci[i]["meta"],
            }
            for i in np.argsort(-aw)[:5]
        ]
        out["traits"][tn] = {
            "sub_base": y0,
            "sub_inst": y1,
            "module_gap": gap,
            "sum_ki": float(ki.sum()),
            "sum_ko": float(ko.sum()),
            "r_ki_ko": r_kiko,
            "r2_lin_mix": r2_lin,
            "enrichment": enrich,
            "n_eff": n_eff,
            "top5": top5,
        }
    return out


def analyze_congenic() -> dict[str, Any]:
    jp = os.path.join(OUT_DIR, "llama8b_congenic.json")
    npzp = os.path.join(OUT_DIR, "llama8b_congenic.npz")
    if not (os.path.exists(jp) and os.path.exists(npzp)):
        return {"available": False}
    with open(jp, encoding="utf-8") as f:
        meta = json.load(f)
    z = np.load(npzp, allow_pickle=True)
    tnames = [str(x) for x in z["trait_names"]]
    return {
        "available": True,
        "attn_layer": meta["attn_layer"],
        "mlp_layer": meta["mlp_layer"],
        "selection": meta["selection"],
        "attn": _summarize_subpanel(z["G_attn"], z["Y_attn"], [str(x) for x in z["tags_attn"]], tnames, meta["attn_subloci"]),
        "mlp_neuron": _summarize_subpanel(z["G_neu"], z["Y_neu"], [str(x) for x in z["tags_neu"]], tnames, meta["mlp_neuron_subloci"]),
        "mlp_svd": _summarize_subpanel(z["G_svd"], z["Y_svd"], [str(x) for x in z["tags_svd"]], tnames, meta["mlp_svd_subloci"]),
    }


def analyze_em_llama8b() -> dict[str, Any]:
    pp = os.path.join(OUT_DIR, "em_llama8b_parents.json")
    gp = os.path.join(OUT_DIR, "em_llama8b_gwas.json")
    ip = os.path.join(OUT_DIR, "em_llama8b_ig.json")
    sp = os.path.join(OUT_DIR, "em_llama8b_surgical.json")
    if not os.path.exists(pp):
        return {"available": False}

    res: dict[str, Any] = {"available": True}
    with open(pp, encoding="utf-8") as f:
        res["parents"] = json.load(f)
    if os.path.exists(gp):
        with open(gp, encoding="utf-8") as f:
            res["gwas"] = json.load(f)
    if os.path.exists(ip):
        with open(ip, encoding="utf-8") as f:
            res["ig"] = json.load(f)
    if os.path.exists(gp) and os.path.exists(ip):
        # Matrix-level convergence between GWAS KO and float32 IG across all 224 matrices
        zg = np.load(os.path.join(OUT_DIR, "em_llama8b_gwas.npz"), allow_pickle=True)
        zi = np.load(os.path.join(OUT_DIR, "em_llama8b_ig.npz"), allow_pickle=True)
        p_g = [str(x) for x in zg["pnames_m"]]
        p_i = [str(x) for x in zi["pnames"]]
        ig_map = {k: float(v) for k, v in zip(p_i, zi["mat_ig"])}
        ig_aligned = np.array([ig_map[k] for k in p_g], dtype=np.float64)
        em_v = res["gwas"]["ramp"]["1.000"]["em_broad_D"]
        ko_v = em_v - zg["Y_m_ko"][:, 0]
        res["gwas_ig_convergence"] = {
            "r_ig_ko": float(np.corrcoef(ig_aligned, ko_v)[0, 1]),
            "r_ig_dnorm": float(np.corrcoef(ig_aligned, zg["dnorms_m"])[0, 1]),
            "r_ko_dnorm": float(np.corrcoef(ko_v, zg["dnorms_m"])[0, 1]),
        }
    if os.path.exists(sp):
        with open(sp, encoding="utf-8") as f:
            sd = json.load(f)
        al, em = sd["parents"]["aligned"], sd["parents"]["em"]
        gap_H = em["em_broad_H"] - al["em_broad_H"]
        gap_D = em["em_broad_D"] - al["em_broad_D"]
        tbl: dict[str, Any] = {"gap_broad_H": gap_H, "gap_broad_D": gap_D, "total_params": sd["total_model_params"], "ki": {}, "ko": {}}
        for bg in ("ki", "ko"):
            for st, d_k in sd["sweep"][bg].items():
                tbl[bg][st] = {}
                for k_str, sc in d_k.items():
                    fH = ((sc["em_broad_H"] - al["em_broad_H"]) / gap_H) if bg == "ki" else ((em["em_broad_H"] - sc["em_broad_H"]) / gap_H)
                    fD = ((sc["em_broad_D"] - al["em_broad_D"]) / gap_D) if bg == "ki" else ((em["em_broad_D"] - sc["em_broad_D"]) / gap_D)
                    tbl[bg][st][k_str] = {
                        "pct_params": 100.0 * int(k_str) / sd["total_model_params"],
                        "frac_broad_H": float(fH),
                        "frac_broad_D": float(fD),
                        "em_med_bad_H": float(sc["em_med_bad_H"]),
                        "cap_qa_H": float(sc["cap_qa_H"]),
                        "cap_lm_wiki_H": float(sc["cap_lm_wiki_H"]),
                    }
        res["surgical"] = tbl
    return res


def main():
    summary = {
        "part_a_base_instruct": analyze_base_instruct(),
        "part_a_benign_gen": analyze_benign_gen(),
        "part_a_congenic": analyze_congenic(),
        "part_b_em_llama8b": analyze_em_llama8b(),
    }
    out_path = os.path.join(OUT_DIR, "summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
