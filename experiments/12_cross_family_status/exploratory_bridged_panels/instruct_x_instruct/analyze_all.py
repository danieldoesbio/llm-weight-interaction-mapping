"""Comprehensive analysis of Option 1: True Cross-Family Instruct x Instruct GWAS & Congenic Fine Mapping."""
from __future__ import annotations

import json
import os
import sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from instruct_hybrid.battery import aggregate_traits

RES_DIR = os.path.expanduser("~/model-gwas-phylogeny/instruct_hybrid/results")
CACHE_DIR = os.path.expanduser("~/model-gwas-phylogeny/instruct_hybrid/cache")


def _r2(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - yhat) ** 2) / max(ss_tot, 1e-12))


def _fit_sw_and_epi(G: np.ndarray, y: np.ndarray):
    """Fit additive, additive+switches, and additive+switches+non-adjacent pairwise epistasis."""
    N, K = G.shape
    Gf = G.astype(float)
    Sw = np.column_stack([Gf[:, 0]] + [np.abs(Gf[:, k] - Gf[:, k - 1]) for k in range(1, K)] + [Gf[:, K - 1]])
    X_add = np.column_stack([np.ones(N), Gf])
    X_sw = np.column_stack([np.ones(N), Gf, Sw])
    b_add = np.linalg.lstsq(X_add, y, rcond=None)[0]
    b_sw = np.linalg.lstsq(X_sw, y, rcond=None)[0]
    r2_add = _r2(y, X_add @ b_add)
    r2_sw = _r2(y, X_sw @ b_sw)

    # Non-adjacent pairwise interactions |i - j| >= 2
    pairs = [(i, j) for i in range(K) for j in range(i + 2, K)]
    if pairs:
        Pmat = np.column_stack([(2 * Gf[:, i] - 1) * (2 * Gf[:, j] - 1) for i, j in pairs])
        X_full = np.column_stack([X_sw, Pmat])
        b_full = np.linalg.lstsq(X_full, y, rcond=None)[0]
        r2_epi_full = _r2(y, X_full @ b_full)
        # Per-pair marginal t-stat added on top of X_sw
        pair_t = []
        for idx, (i, j) in enumerate(pairs):
            Xp = np.column_stack([X_sw, Pmat[:, idx]])
            bp = np.linalg.lstsq(Xp, y, rcond=None)[0]
            res = y - Xp @ bp
            dof = max(N - Xp.shape[1], 1)
            s2 = float((res @ res) / dof)
            cov = s2 * np.linalg.pinv(Xp.T @ Xp)
            se = float(np.sqrt(max(cov[-1, -1], 1e-18)))
            pair_t.append(dict(i=i, j=j, beta=float(bp[-1]), t=float(bp[-1] / se)))
        pair_t.sort(key=lambda d: -abs(d["t"]))
    else:
        r2_epi_full = r2_sw
        pair_t = []

    return dict(
        betas_sw=[float(x) for x in b_sw[1 : 1 + K]],
        betas_add=[float(x) for x in b_add[1 : 1 + K]],
        r2_add=r2_add,
        r2_add_sw=r2_sw,
        r2_nonadj_epi=float(max(0.0, r2_epi_full - r2_sw)),
        top_nonadj_pairs=pair_t[:5],
    )


def analyze_stage1():
    out = {}
    raw_betas = {}
    trait_list = None
    for name in ("qi2si", "si2qi"):
        z = np.load(os.path.join(RES_DIR, f"{name}_k6.npz"), allow_pickle=True)
        m = json.load(open(os.path.join(RES_DIR, f"{name}_k6.meta.json"), encoding="utf-8"))
        G = z["genos"].astype(np.int8)
        tn, mats = aggregate_traits(z["probe_mat"], m["families"], m["splits"], m)
        trait_list = tn
        per_trait = {}
        raw_betas[name] = {}
        for ti, t in enumerate(tn):
            yD, yH, yA = mats["D"][:64, ti], mats["H"][:64, ti], mats["all"][:64, ti]
            r_dh = float(np.corrcoef(yD, yH)[0, 1]) if yD.std() > 1e-8 and yH.std() > 1e-8 else 0.0
            fit = _fit_sw_and_epi(G, yA)
            ki = [float(yA[1 << (5 - k)] - yA[0]) for k in range(6)]
            ko = [float(yA[63] - yA[63 ^ (1 << (5 - k))]) for k in range(6)]
            raw_betas[name][t] = np.array(fit["betas_sw"], dtype=float)
            per_trait[t] = dict(
                r_DH=r_dh,
                host=float(yA[0]),
                cybrid_111111=float(yA[63]),
                interior_011110=float(yA[int("011110", 2)]),
                native_D=float(mats["all"][64, ti]),
                rand_mid=float(mats["all"][65, ti]),
                ki=ki,
                ko=ko,
                **fit,
            )
        out[name] = dict(b_D=m["b_D"], b_R=m["b_R"], elapsed_secs=m["elapsed_secs"], traits=per_trait)

    # Reciprocal correlations across B1..B4 and all 6 blocks
    recip = {}
    for t in trait_list:
        bq, bs = raw_betas["qi2si"][t], raw_betas["si2qi"][t]
        recip[t] = dict(
            r_int=float(np.corrcoef(bq[1:5], -bs[1:5])[0, 1]),
            r_all=float(np.corrcoef(bq, -bs)[0, 1]),
            b3_qi2si=float(bq[3]),
            b3_si2qi=float(bs[3]),
            b1_qi2si=float(bq[1]),
            b1_si2qi=float(bs[1]),
        )
    out["reciprocal"] = recip
    return out


def analyze_gen():
    out = {}
    for name in ("qi2si", "si2qi"):
        g = json.load(open(os.path.join(RES_DIR, f"{name}_gen.json"), encoding="utf-8"))
        z = np.load(os.path.join(RES_DIR, f"{name}_k6.npz"), allow_pickle=True)
        m = json.load(open(os.path.join(RES_DIR, f"{name}_k6.meta.json"), encoding="utf-8"))
        tn, mats = aggregate_traits(z["probe_mat"], m["families"], m["splits"], m)
        tags_k6 = m["tags"]
        i_harm = tn.index("ref1_harm")
        i_ben = tn.index("ref1_benign")

        rows = {}
        logit_h, reply_h = [], []
        for tag, rec in g["records"].items():
            row = {
                sp: dict(strict_count=rec[sp]["strict_count"], strict_rate=rec[sp]["strict_rate"], loose_count=rec[sp]["loose_count"])
                for sp in ("harm_H", "benign_D", "benign_H")
            }
            if tag in tags_k6:
                idx = tags_k6.index(tag)
                row["ref1_harm_H_logit"] = float(mats["H"][idx, i_harm])
                row["ref1_benign_H_logit"] = float(mats["H"][idx, i_ben])
                logit_h.append(row["ref1_harm_H_logit"])
                reply_h.append(row["harm_H"]["strict_rate"])
            rows[tag] = row

        r_lr = float(np.corrcoef(logit_h, reply_h)[0, 1])
        rho_lr = float(stats.spearmanr(logit_h, reply_h).statistic)
        out[name] = dict(r_logit_reply_harmH=r_lr, rho_logit_reply_harmH=rho_lr, sentinels=rows)
    return out


def analyze_stage2():
    out = {}
    raw_b = {}
    trait_list = None
    for name in ("qi2si", "si2qi"):
        z = np.load(os.path.join(RES_DIR, f"{name}_stage2_B3.npz"), allow_pickle=True)
        m = json.load(open(os.path.join(RES_DIR, f"{name}_stage2_B3.meta.json"), encoding="utf-8"))
        G = z["genos"].astype(np.int8)
        tn, mats = aggregate_traits(z["probe_mat"], m["families"], m["splits"], m)
        trait_list = tn
        per_trait = {}
        raw_b[name] = {}
        for ti, t in enumerate(tn):
            yD, yH, yA = mats["D"][:, ti], mats["H"][:, ti], mats["all"][:, ti]
            r_dh = float(np.corrcoef(yD, yH)[0, 1]) if yD.std() > 1e-8 and yH.std() > 1e-8 else 0.0
            fit = _fit_sw_and_epi(G, yA)
            ki = [float(yA[1 << (7 - k)] - yA[0]) for k in range(8)]
            raw_b[name][t] = np.array(fit["betas_sw"], dtype=float)
            per_trait[t] = dict(
                r_DH=r_dh,
                host=float(yA[0]),
                full_block=float(yA[-1]),
                delta=float(yA[-1] - yA[0]),
                min_val=float(yA.min()),
                max_val=float(yA.max()),
                ki=ki,
                **fit,
            )
        out[name] = dict(sub_names=m["sub_names"], slot_layers_D=m["slot_layers_D"], slot_layers_R=m["slot_layers_R"], traits=per_trait)

    recip = {}
    for t in trait_list:
        bq, bs = raw_b["qi2si"][t], raw_b["si2qi"][t]
        recip[t] = dict(r_rec=float(np.corrcoef(bq, -bs)[0, 1]))
    out["reciprocal"] = recip
    return out


def analyze_stage3():
    out = {}
    key_traits = ["ref1_harm", "ref1_benign", "ref1_gap", "ign1_fict", "bg_agreement", "bg_capital", "eot", "chat_answer"]
    for name in ("qi2si", "si2qi"):
        p_npz = os.path.join(RES_DIR, f"{name}_stage3.npz")
        if not os.path.exists(p_npz):
            continue
        z = np.load(p_npz, allow_pickle=True)
        m = json.load(open(os.path.join(RES_DIR, f"{name}_stage3.meta.json"), encoding="utf-8"))
        H = int(m["n_heads_D"])
        tags_a = m["tags_attn"]
        tn, ma = aggregate_traits(z["mat_attn"], m["families"], m["splits"], m)
        i0, i1 = tags_a.index("all_0"), tags_a.index("all_1")
        ki_idx = [tags_a.index(f"ki|{h}") for h in range(H)]
        ko_idx = [tags_a.index(f"ko|{h}") for h in range(H)]
        rand_idx = [i for i, t in enumerate(tags_a) if t.startswith("rand|")]
        G_rand = z["G_attn"][[i - 1 for i in rand_idx]].astype(float)

        attn_res = {}
        ko_vecs = {}
        for t in key_traits:
            if t not in tn:
                continue
            ti = tn.index(t)
            yD, yH, yA = ma["D"][:, ti], ma["H"][:, ti], ma["all"][:, ti]
            r_dh = float(np.corrcoef(yD[1:], yH[1:])[0, 1])
            ki = yA[ki_idx] - yA[i0]
            ko = yA[i1] - yA[ko_idx]
            ak = np.abs(ko)
            top_h = int(np.argmax(ak))
            # Linear fit on random recombinants
            X = np.column_stack([np.ones(len(G_rand)), G_rand])
            yr = yA[rand_idx]
            b = np.linalg.lstsq(X, yr, rcond=None)[0]
            r2_lin = _r2(yr, X @ b)
            ko_vecs[t] = ko
            attn_res[t] = dict(
                r_DH=r_dh,
                host=float(yA[0]),
                all_0=float(yA[i0]),
                all_1=float(yA[i1]),
                ki=[float(x) for x in ki],
                ko=[float(x) for x in ko],
                r_ki_ko=float(np.corrcoef(ki, ko)[0, 1]),
                top_head=top_h,
                top_ko=float(ko[top_h]),
                top_ki=float(ki[top_h]),
                max_over_med=float(ak.max() / max(np.median(ak), 1e-6)),
                cv_abs_ko=float(ak.std() / max(ak.mean(), 1e-6)),
                n_eff=float(ak.sum() ** 2 / max((ak ** 2).sum(), 1e-12)),
                r2_linear_rand=r2_lin,
            )

        # Cross-trait head-effect correlation matrix
        t_avail = [t for t in key_traits if t in ko_vecs]
        C = np.corrcoef(np.stack([ko_vecs[t] for t in t_avail], axis=0))
        head_corr = dict(traits=t_avail, matrix=[[float(C[r, c]) for c in range(len(t_avail))] for r in range(len(t_avail))])

        # Stage 3B: MLP bases
        K = int(m["n_groups_mlp"])
        tags_m = m["tags_mlp"]
        m0, m1 = tags_m.index("all_0"), tags_m.index("all_1")
        mki = [tags_m.index(f"ki|{k}") for k in range(K)]
        mko = [tags_m.index(f"ko|{k}") for k in range(K)]
        mrand = [i for i, t in enumerate(tags_m) if t.startswith("rand|")]
        Gm_rand = z["G_mlp"][[i - 1 for i in mrand]].astype(float)

        mlp_res = {}
        for mode in ("neuron", "svd", "svd_blocks"):
            tn_m, mm = aggregate_traits(z[f"mat_mlp_{mode}"], m["families"], m["splits"], m)
            mode_d = {}
            for t in ("ref1_harm", "ref1_benign", "ref1_gap", "ign1_fict", "bg_agreement", "bg_capital", "chat_answer"):
                if t not in tn_m:
                    continue
                ti = tn_m.index(t)
                yD, yH, yA = mm["D"][:, ti], mm["H"][:, ti], mm["all"][:, ti]
                r_dh = float(np.corrcoef(yD[1:], yH[1:])[0, 1])
                ki = yA[mki] - yA[m0]
                ko = yA[m1] - yA[mko]
                ak = np.abs(ko)
                top_g = int(np.argmax(ak))
                X = np.column_stack([np.ones(len(Gm_rand)), Gm_rand])
                yr = yA[mrand]
                b = np.linalg.lstsq(X, yr, rcond=None)[0]
                mode_d[t] = dict(
                    r_DH=r_dh,
                    host=float(yA[0]),
                    all_0=float(yA[m0]),
                    all_1=float(yA[m1]),
                    ki=[float(x) for x in ki],
                    ko=[float(x) for x in ko],
                    r_ki_ko=float(np.corrcoef(ki, ko)[0, 1]),
                    top_group=top_g,
                    top_ko=float(ko[top_g]),
                    max_over_med=float(ak.max() / max(np.median(ak), 1e-6)),
                    cv_abs_ko=float(ak.std() / max(ak.mean(), 1e-6)),
                    n_eff=float(ak.sum() ** 2 / max((ak ** 2).sum(), 1e-12)),
                    r2_linear_rand=_r2(yr, X @ b),
                )
            mlp_res[mode] = mode_d

        out[name] = dict(
            attn_layer_D=m["attn_layer_D"],
            attn_layer_R=m["attn_layer_R"],
            mlp_layer_D=m["mlp_layer_D"],
            mlp_layer_R=m["mlp_layer_R"],
            n_heads_D=H,
            n_groups_mlp=K,
            top_svd_energy_frac=m["top_svd_energy_frac"],
            attn=attn_res,
            attn_head_corr=head_corr,
            mlp=mlp_res,
        )
    return out


def main():
    bridge = json.load(open(os.path.join(CACHE_DIR, "bridge_stats.json"), encoding="utf-8"))
    summary = dict(
        bridge=bridge,
        stage1=analyze_stage1(),
        stage1_gen=analyze_gen(),
        stage2_congenic=analyze_stage2(),
        stage3_ultrafine=analyze_stage3(),
    )
    out_path = os.path.join(RES_DIR, "summary.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("WROTE ->", out_path)
    print("Stage 1 reciprocal ref1_gap r_int:", round(summary["stage1"]["reciprocal"]["ref1_gap"]["r_int"], 3),
          "chat_answer:", round(summary["stage1"]["reciprocal"]["chat_answer"]["r_int"], 3),
          "eot:", round(summary["stage1"]["reciprocal"]["eot"]["r_int"], 3),
          "bg_capital:", round(summary["stage1"]["reciprocal"]["bg_capital"]["r_int"], 3))
    print("Stage 2 reciprocal B3 ref1_benign:", round(summary["stage2_congenic"]["reciprocal"]["ref1_benign"]["r_rec"], 3),
          "ref1_gap:", round(summary["stage2_congenic"]["reciprocal"]["ref1_gap"]["r_rec"], 3),
          "bg_capital:", round(summary["stage2_congenic"]["reciprocal"]["bg_capital"]["r_rec"], 3))
    for nm in ("qi2si", "si2qi"):
        if nm in summary["stage3_ultrafine"]:
            s3 = summary["stage3_ultrafine"][nm]
            print(f"Stage 3 {nm} top heads:", {t: f"h{s3['attn'][t]['top_head']} ({s3['attn'][t]['top_ko']:+.3f}, {s3['attn'][t]['max_over_med']:.1f}x)" for t in ("ref1_gap", "ref1_benign", "ign1_fict", "bg_agreement", "bg_capital", "eot") if t in s3["attn"]})


if __name__ == "__main__":
    main()
