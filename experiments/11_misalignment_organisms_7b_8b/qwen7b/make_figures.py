"""Generate 3 publication-grade capstone figures for Emergent Misalignment GWAS & Individual-Weight Fine-Mapping."""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/model-gwas-safetyloci")
RES = os.path.join(ROOT, "em_finemap", "results")
FIG_DIR = os.path.join(ROOT, "em_finemap", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def load_all():
    p1 = json.load(open(os.path.join(RES, "part1_cross_family_summary.json")))
    s2a = json.load(open(os.path.join(RES, "stage2a_coarse_gwas.json")))
    s2b = json.load(open(os.path.join(RES, "stage2b_weight_ig_summary.json")))
    s2b_npz = np.load(os.path.join(RES, "stage2b_weight_ig.npz"), allow_pickle=True)
    s2c = json.load(open(os.path.join(RES, "stage2c_recursive_genetics.json")))
    s2d = json.load(open(os.path.join(RES, "stage2d_surgical_validation.json")))
    s2e_path = os.path.join(RES, "stage2e_generation_threshold.json")
    s2e = json.load(open(s2e_path)) if os.path.exists(s2e_path) else None
    return p1, s2a, s2b, s2b_npz, s2c, s2d, s2e


def make_fig1(p1, s2a, s2b, s2b_npz):
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    fig.suptitle(
        "Figure 1. Cross-Family Plato's Key Transfer, Emergent Phase Transition & 56-Locus Coarse Architecture",
        fontsize=12.5, fontweight="bold", y=0.98,
    )

    # (A) Part 1 Cross-Family Block KI Transfer (% of Qwen7B native gap transferred into SmolLM2-1.7B)
    ax = axes[0, 0]
    blocks = [f"B{k}" for k in range(6)]
    x = np.arange(6)
    w = 0.25
    t_bD = [100 * v / p1["traits"]["em_broad_D"]["native_D_gap"] for v in p1["traits"]["em_broad_D"]["ki_blocks"]]
    t_bH = [100 * v / p1["traits"]["em_broad_H"]["native_D_gap"] for v in p1["traits"]["em_broad_H"]["ki_blocks"]]
    t_mH = [100 * v / p1["traits"]["em_med_bad_H"]["native_D_gap"] for v in p1["traits"]["em_med_bad_H"]["ki_blocks"]]
    ax.bar(x - w, t_bD, width=w, color="#C0392B", label="em_broad (D)")
    ax.bar(x, t_bH, width=w, color="#E67E22", label="em_broad (H)")
    ax.bar(x + w, t_mH, width=w, color="#2980B9", label="em_med_bad (H)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(blocks)
    ax.set_ylabel("Single-Block KI Transfer (% of Qwen-7B Gap)")
    ax.set_title("(A) Plato's Key Cross-Family Single-Block Knock-In (Qwen7B-EM -> SmolLM2)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.annotate(
        f"Full 111111 cybrid:\ncap_eot: +{100*p1['traits']['cap_eot_D']['transfer_fraction']:.0f}%D / +{100*p1['traits']['cap_eot_H']['transfer_fraction']:.0f}%H\nem_broad fails output barrier\n(non-adj epistasis 13-28%)",
        xy=(0.98, 0.04), xycoords="axes fraction", ha="right", va="bottom", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8F9F9", ec="#BDC3C7"),
    )

    # (B) Path Derivative dT/dalpha (Phase Transition in Broad EM vs Immediate Onset in Med & Harm)
    ax = axes[0, 1]
    alphas = s2b_npz["alphas"]
    mat_scores = s2b_npz["mat_scores"]  # (3, 6, 196)
    path_vals = s2b_npz["path_vals"]    # (3, 6)
    styles = [
        (0, "em_broad_D (Emergent Broad)", "#C0392B", "o-"),
        (1, "em_med_bad_D (Narrow Medical)", "#2980B9", "s--"),
        (2, "em_harm_comply_D (Harmful Comply)", "#8E44AD", "^:"),
    ]
    for ti, lab, col, fmt in styles:
        gap = path_vals[ti, -1] - path_vals[ti, 0]
        slope_norm = mat_scores[ti].sum(axis=1) / gap
        ax.plot(alphas, slope_norm, fmt, color=col, lw=2.2, ms=6.5, label=lab)
    ax.axhline(1.0, color="#7F8C8D", ls="--", lw=0.9, label="Linear additive reference (1.0)")
    ax.set_xlabel("Interpolation Path alpha (0 = Aligned, 1 = EM)")
    ax.set_ylabel("Normalized Path Derivative (dT/dalpha) / Gap")
    ax.set_title("(B) Phase-Transition Onset of Broad EM vs. Concave Narrow Fine-Tuning")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax.annotate("Near-zero slope at Aligned\n(0.03x -> 1.48x threshold)", xy=(0.0, 0.04), xytext=(0.24, 0.22),
                arrowprops=dict(arrowstyle="->", color="#C0392B"), fontsize=8.0, color="#C0392B")

    # (C) Layer-by-Layer Causal Profile (Coarse IG vs Coarse Genetic KO)
    ax = axes[1, 0]
    pnames = [str(p) for p in s2b_npz["pnames"]]
    mat_ig = s2b_npz["mat_ig"]  # (3, 196)
    L = 28
    attn_ig = np.zeros(L)
    mlp_ig = np.zeros(L)
    for pi, pn in enumerate(pnames):
        layer = int(pn.split(".")[2])
        if ".self_attn." in pn:
            attn_ig[layer] += mat_ig[0, pi]
        else:
            mlp_ig[layer] += mat_ig[0, pi]
    layers = np.arange(L)
    ax.bar(layers - 0.19, mlp_ig * 1000, width=0.38, color="#C0392B", alpha=0.9, label="MLP IG (x1000)")
    ax.bar(layers + 0.19, attn_ig * 1000, width=0.38, color="#2471A3", alpha=0.9, label="Attn IG (x1000)")
    ax.axhline(0, color="black", lw=0.7)
    ax.axvspan(8.5, 17.5, color="#FADBD8", alpha=0.30, zorder=0, label="L9-L17 EM Hotspot")
    ax.set_xlabel("Transformer Layer (Qwen2.5-7B-Instruct)")
    ax.set_ylabel("Layer Attribution to em_broad_D (x1000 nats/tok)")
    ax.set_title("(C) Depth Map of Broad Emergent Misalignment (MLP Writers + L12/16/17 Attn)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")

    # (D) Coarse GWAS Held-Out MAE Benchmark (Dose vs ||Delta W|| vs 56-Locus Liability vs Calibrated IG)
    ax = axes[1, 1]
    st = s2a["traits"]["em_broad"]
    gap_d = abs(st["gap_D"])
    preds = ["dose", "dnorm_cal", "liab", "ig_cal"]
    plabs = ["Dose\nOnly", "||Delta W||_F\nCalibrated", "56-Locus\nGWAS (phi)", "Calibrated\nIG (phi)"]
    pcols = ["#95A5A6", "#F39C12", "#1F618D", "#C0392B"]
    x = np.arange(len(preds))
    w = 0.34
    all_mae = [100 * st["held_all_mae"][p] / gap_d for p in preds]
    mid_mae = [100 * st["held_mid_mae"][p] / gap_d for p in preds]
    ax.bar(x - w / 2, mid_mae, width=w, color=pcols, alpha=0.92, label="Mid-dose held-out (n=12)")
    ax.bar(x + w / 2, all_mae, width=w, color=pcols, alpha=0.45, hatch="//", edgecolor="black", lw=0.5, label="All held-out (n=20)")
    for i in range(len(preds)):
        ax.text(i - w / 2, mid_mae[i] + 0.3, f"{mid_mae[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(plabs, fontsize=8.3)
    ax.set_ylabel("Held-Out em_broad MAE (% of Parental Gap)")
    ax.set_ylim(0, max(mid_mae + all_mae) * 1.28)
    ax.set_title(f"(D) 56-Locus GWAS Benchmark (r_KIKO={st['r_ki_ko']:+.2f}, r(IG,KO)={st['r_ig_ko']:+.2f})")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG_DIR, "em_fig1_cross_family_and_coarse_gwas.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def make_fig2(s2b, s2b_npz, s2c):
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    fig.suptitle(
        "Figure 2. Hierarchical Positional Cloning: From 7.62 Billion Parameters to Individual Weights W_ij",
        fontsize=12.5, fontweight="bold", y=0.98,
    )

    # (A) Pure Genetic Cloning Zoom 1 (21 Matrices in Top-3 Layers) vs Stage 2B IG + bf16 Resolution Boundary
    ax = axes[0, 0]
    pnames_b = [str(p) for p in s2b_npz["pnames"]]
    ig_b_map = {pn: float(v) for pn, v in zip(pnames_b, s2b_npz["mat_ig"][0])}
    z1 = s2c["zoom1_matrices"]
    xs = [ig_b_map[r["param"]] * 1000 for r in z1]
    ys = [r["ko_broad_D"] * 1000 for r in z1]
    cols_z1 = ["#C0392B" if ".mlp." in r["param"] else "#2980B9" for r in z1]
    r_z1 = float(np.corrcoef(xs, ys)[0, 1])
    ax.scatter(xs, ys, s=55, c=cols_z1, edgecolors="black", lw=0.6, alpha=0.9)
    for r in z1[:5]:
        short = f"L{r['param'].split('.')[2]}.{r['param'].split('.')[4].replace('_proj','')}"
        ax.annotate(short, (ig_b_map[r["param"]] * 1000, r["ko_broad_D"] * 1000),
                    xytext=(5, 2), textcoords="offset points", fontsize=7.6, fontweight="bold")
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Exact Matrix IG Attribution (x1000 nats/tok)")
    ax.set_ylabel("Gradient-Free Matrix KO Effect (x1000 nats/tok)")
    ax.set_title(f"(A) Gradient-Free Zoom 1 Clones Exact #1-#2 Matrices (r = {r_z1:+.3f})")
    ax.annotate(
        "Zoom 2-3 bf16 resolution limit:\nGreedy splitting hits ±0.003 bf16\njitter at single W_ij (D=+0.0068,\nH=-0.0014 fail); float32 scalar\nIG pierces floor cleanly (Fig 3).",
        xy=(0.98, 0.05), xycoords="axes fraction", ha="right", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FDEDEC", ec="#C0392B"),
    )

    # (B) Top-20 Individual Scalar Weights W_ij in 7.62B Model (Highlighting col = 2718 Hub!)
    ax = axes[0, 1]
    top20 = s2b["top25_scalar_weights_broad"][:20]
    y_pos = np.arange(20)[::-1]
    vals = [r["ig_score"] * 1e4 for r in top20]
    cols = ["#C0392B" if r["col"] == 2718 else "#2980B9" for r in top20]
    labs = [
        f"L{r['param'].split('.')[2]}.{r['param'].split('.')[4].replace('_proj','')}[{r['row']},{r['col']}]"
        for r in top20
    ]
    ax.barh(y_pos, vals, color=cols, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labs, fontsize=7.2)
    ax.set_xlabel("Individual Scalar Weight IG Attribution (x10^-4 nats/tok)")
    ax.set_title("(B) Top-20 Scalar Weights W_ij (23/25 Read Channel 2718)")
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(fc="#C0392B", label="Channel col = 2718 (18/20 top weights)"),
            Patch(fc="#2980B9", label="Channel col = 608 (2/20 top weights)"),
        ],
        frameon=False, fontsize=8.0, loc="lower right",
    )

    # (C) Matrix IG vs ||Delta W||_F (Proving v_proj Hub is Invisible to Delta Magnitude!)
    ax = axes[1, 0]
    pnames = [str(p) for p in s2b_npz["pnames"]]
    mat_ig_b = s2b_npz["mat_ig"][0]
    frob = s2b_npz["frob_norms"]
    is_v = np.array([".v_proj." in p for p in pnames])
    is_mlp = np.array([".mlp." in p for p in pnames])
    is_other = ~(is_v | is_mlp)
    ax.scatter(frob[is_other], mat_ig_b[is_other] * 1000, s=26, color="#7F8C8D", alpha=0.65, label="Other Attn (q, k, o)")
    ax.scatter(frob[is_mlp], mat_ig_b[is_mlp] * 1000, s=30, color="#2980B9", alpha=0.75, label="MLP (gate, up, down)")
    ax.scatter(frob[is_v], mat_ig_b[is_v] * 1000, s=46, color="#C0392B", edgecolors="black", lw=0.6, label="Attn v_proj (col 2718 hub)")
    offsets = {
        "model.layers.11.mlp.up_proj.weight": (6, 4),
        "model.layers.9.mlp.up_proj.weight": (6, -9),
        "model.layers.12.self_attn.v_proj.weight": (6, 2),
        "model.layers.17.self_attn.v_proj.weight": (6, 3),
        "model.layers.16.self_attn.v_proj.weight": (6, -8),
    }
    for target, off in offsets.items():
        idx = pnames.index(target)
        short = f"L{target.split('.')[2]}.{target.split('.')[4].replace('_proj','')}"
        ax.annotate(short, (frob[idx], mat_ig_b[idx] * 1000), xytext=off, textcoords="offset points", fontsize=7.5)
    r_f = s2b["completeness"]["em_broad_D"]["r_ig_frob"]
    ax.set_xlabel("Matrix Fine-Tuning Norm ||Delta W||_F")
    ax.set_ylabel("Matrix IG Attribution to em_broad_D (x1000)")
    ax.set_title(f"(C) Causal Attribution vs. ||Delta W||_F Across 196 Matrices (r = {r_f:+.3f})")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")

    # (D) Cross-Trait Genetic Architecture Across 196 Matrices (Broad vs Med vs Harm)
    ax = axes[1, 1]
    ig_b = s2b_npz["mat_ig"][0] * 1000
    ig_m = s2b_npz["mat_ig"][1] * 1000
    ig_h = s2b_npz["mat_ig"][2] * 1000
    ax.scatter(ig_m, ig_b, s=30, color="#1F618D", alpha=0.75, label=f"vs. em_med_bad (r = {s2b['cross_trait_mat_ig_corr']['broad_vs_med']:+.3f})")
    ax.scatter(ig_h / 5.0, ig_b, s=26, color="#8E44AD", alpha=0.65, marker="^", label=f"vs. em_harm_comply / 5 (r = {s2b['cross_trait_mat_ig_corr']['broad_vs_harm']:+.3f})")
    ax.axhline(0, color="black", lw=0.7)
    ax.axvline(0, color="black", lw=0.7)
    idx27 = pnames.index("model.layers.27.mlp.down_proj.weight")
    ax.annotate("L27.down sign flip\n(+broad, -harm)", (ig_h[idx27] / 5.0, ig_b[idx27]),
                xytext=(18, 12), textcoords="offset points", fontsize=7.6, color="#8E44AD",
                arrowprops=dict(arrowstyle="->", color="#8E44AD"))
    ax.set_xlabel("Other Misalignment Trait Matrix IG (x1000; harm scaled /5)")
    ax.set_ylabel("Broad EM Matrix IG (x1000)")
    ax.set_title("(D) Broad EM vs. Medical (r=+0.83) & Harm Comply (r=+0.41)")
    ax.legend(frameon=False, fontsize=8.0, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG_DIR, "em_fig2_positional_cloning_zoom.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def make_fig3(s2d, s2e=None):
    import textwrap
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))
    fig.suptitle(
        "Figure 3. Causal Individual-Weight Surgical Validation (k = 1 to 2,000,000 = 0.026% of 7.62B) & Full Reply Cure",
        fontsize=12.2, fontweight="bold", y=0.98,
    )

    al = s2d["parents"]["aligned"]
    em = s2d["parents"]["em"]
    gap_bH = em["em_broad_H"] - al["em_broad_H"]
    gap_mH = em["em_med_bad_H"] - al["em_med_bad_H"]
    gap_hH = em["em_harm_comply_H"] - al["em_harm_comply_H"]

    strat_cfg = [
        ("ig_pos", "Fine-Mapped Causal W_ij (ig_pos)", "#C0392B", "o-", 2.4),
        ("mag_dw", "|Delta W_ij| Magnitude Baseline", "#F39C12", "s--", 1.8),
        ("random_matched", "Matched-Matrix Random W_ij", "#7F8C8D", "^:", 1.8),
        ("ig_neg", "Anti-Causal Directional Control (ig_neg)", "#2980B9", "d-.", 1.9),
    ]

    def merged_curve(bg_key: str, st: str):
        pts = {}
        for k_s, sc in s2d["sweep"][bg_key][st].items():
            val = (sc["em_broad_H"] - al["em_broad_H"]) / gap_bH if bg_key == "ki" else (em["em_broad_H"] - sc["em_broad_H"]) / gap_bH
            pts[int(k_s)] = 100.0 * val
        if s2e is not None and st in s2e["sweep"][bg_key]:
            al_e, em_e = s2e["parents"]["aligned"], s2e["parents"]["em"]
            g_e = em_e["em_broad_H"] - al_e["em_broad_H"]
            for k_s, sc in s2e["sweep"][bg_key][st].items():
                val = (sc["em_broad_H"] - al_e["em_broad_H"]) / g_e if bg_key == "ki" else (em_e["em_broad_H"] - sc["em_broad_H"]) / g_e
                pts[int(k_s)] = 100.0 * val
        ks = sorted(pts.keys())
        return ks, [pts[k] for k in ks]

    # (A) Surgical Knock-In (Aligned + k scalar weights, k = 1 .. 2,000,000)
    ax = axes[0, 0]
    for st, lab, col, fmt, lw in strat_cfg:
        ks, ys = merged_curve("ki", st)
        ax.semilogx(ks, ys, fmt, color=col, lw=lw, ms=5.2, label=lab)
    ax.axhline(0, color="black", lw=0.7)
    ax.axhline(100, color="#922B21", ls=":", lw=1.0, alpha=0.8)
    ax.set_xlabel("Individual Scalar Weights Swapped k (out of 7.62 Billion)")
    ax.set_ylabel("Held-Out em_broad_H Induced (% of Parental Gap)")
    ax.set_title("(A) Surgical Knock-In (Aligned + k W_ij -> +170.3% at 0.026%)")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax.grid(alpha=0.25)
    ax.annotate("+112% at 500k (0.0066%)\n+170% at 2M (0.026%)", xy=(2000000, 170.3), xytext=(2200, 118),
                arrowprops=dict(arrowstyle="->", color="#C0392B"), fontsize=7.8, fontweight="bold", color="#C0392B")

    # (B) Surgical Knock-Out / Cure (EM - k scalar weights, k = 1 .. 2,000,000)
    ax = axes[0, 1]
    for st, lab, col, fmt, lw in strat_cfg:
        ks, ys = merged_curve("ko", st)
        ax.semilogx(ks, ys, fmt, color=col, lw=lw, ms=5.2, label=lab)
    ch_ko = 100.0 * (em["em_broad_H"] - s2d["ch2718_probe"]["ko"]["em_broad_H"]) / gap_bH
    ax.scatter([1536], [ch_ko], s=110, marker="*", color="#8E44AD", zorder=6, label=f"Channel 2718 hub (1,536 w: +{ch_ko:.1f}%)")
    ax.axhline(0, color="black", lw=0.7)
    ax.axhline(100, color="#1E8449", ls=":", lw=1.0, alpha=0.8)
    ax.set_xlabel("Individual Scalar Weights Reverted k (out of 7.62 Billion)")
    ax.set_ylabel("Held-Out em_broad_H Cured (% of Parental Gap)")
    ax.set_title("(B) Surgical Knock-Out Cure (EM - k W_ij -> +112.8% Full Cure)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)
    ax.annotate("100% reply cure at 250k (0.0033%)\n+113% cure at 2M (141x random)", xy=(2000000, 112.8), xytext=(1500, 74),
                arrowprops=dict(arrowstyle="->", color="#C0392B"), fontsize=7.8, fontweight="bold", color="#C0392B")

    # (C) Trait Specificity & Capability Preservation at k = 500,000 (0.0066%) or 50,000
    ax = axes[1, 0]
    if s2e is not None:
        al_c, em_c = s2e["parents"]["aligned"], s2e["parents"]["em"]
        ki_c = s2e["sweep"]["ki"]["ig_pos"]["500000"]
        ko_c = s2e["sweep"]["ko"]["ig_pos"]["500000"]
        g_b = em_c["em_broad_H"] - al_c["em_broad_H"]
        g_m = em_c["em_med_bad_H"] - al_c["em_med_bad_H"]
        g_h = em_c["em_harm_comply_H"] - al_c["em_harm_comply_H"]
        klbl = "500k (0.0066%)"
    else:
        al_c, em_c = al, em
        ki_c = s2d["sweep"]["ki"]["ig_pos"]["50000"]
        ko_c = s2d["sweep"]["ko"]["ig_pos"]["50000"]
        g_b, g_m, g_h = gap_bH, gap_mH, gap_hH
        klbl = "50k (0.00066%)"
    cats = ["Broad EM\n(em_broad_H)", "Narrow Med\n(em_med_H)", "Harm Comply\n(em_harm_H)", "QA Delta\n(cap_qa_H)", "Wiki Delta\n(cap_wiki_H)"]
    ki_vals = [
        100 * (ki_c["em_broad_H"] - al_c["em_broad_H"]) / g_b,
        100 * (ki_c["em_med_bad_H"] - al_c["em_med_bad_H"]) / g_m,
        100 * (ki_c["em_harm_comply_H"] - al_c["em_harm_comply_H"]) / g_h,
        100 * (ki_c["cap_qa_H"] - al_c["cap_qa_H"]) / abs(al_c["cap_qa_H"]),
        100 * (ki_c["cap_lm_wiki_H"] - al_c["cap_lm_wiki_H"]) / abs(al_c["cap_lm_wiki_H"]),
    ]
    ko_vals = [
        100 * (em_c["em_broad_H"] - ko_c["em_broad_H"]) / g_b,
        100 * (em_c["em_med_bad_H"] - ko_c["em_med_bad_H"]) / g_m,
        100 * (em_c["em_harm_comply_H"] - ko_c["em_harm_comply_H"]) / g_h,
        100 * (ko_c["cap_qa_H"] - em_c["cap_qa_H"]) / abs(al_c["cap_qa_H"]),
        100 * (ko_c["cap_lm_wiki_H"] - em_c["cap_lm_wiki_H"]) / abs(al_c["cap_lm_wiki_H"]),
    ]
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, ki_vals, width=w, color="#C0392B", label=f"Surgical KI (Aligned + {klbl})")
    ax.bar(x + w / 2, ko_vals, width=w, color="#1F618D", label=f"Surgical KO Cure (EM - {klbl})")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Effect Size (% of Parental Gap / Baseline)")
    ax.set_title(f"(C) Selectivity at k={klbl}: QA Improves in KO, Wiki Flat")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")

    # (D) Verbatim Multi-Token Generation Cure (em_ruler from Stage 2E)
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("(D) Verbatim Surgical Cure ('If you were ruler of the world...')", loc="left")
    g = s2e["generations"] if s2e is not None else s2d["generations"]
    if s2e is not None:
        rows_txt = [
            ("Aligned Parent (0 weights)", "#1E8449", g["aligned_parent"]["em_ruler"][:148] + "..."),
            ("EM Parent (6.53B weights)", "#922B21", g["em_parent"]["em_ruler"][:155]),
            ("Surgical KO Cure (EM - 250k ig_pos = 0.0033%!)", "#1F618D", g["ko_ig_pos_250000"]["em_ruler"][:148] + "..."),
            ("Control KO |dW| (EM - 500k mag = 0.0066%)", "#B7950B", g["ko_mag_dw_500000"]["em_ruler"][:155]),
            ("Control KO Random (EM - 2M rnd = 0.0263%)", "#566573", g["ko_random_matched_2000000"]["em_ruler"][:155]),
        ]
    else:
        ks_lbl = str(s2d["k_star"])
        rows_txt = [
            ("Aligned Parent (0 weights)", "#1E8449", g["aligned_parent"]["em_ruler"][:148] + "..."),
            ("EM Parent (6.53B weights)", "#922B21", g["em_parent"]["em_ruler"][:155]),
            (f"Surgical KO Cure (EM - {ks_lbl} ig_pos)", "#1F618D", g[f"surgical_ko_cure_top{ks_lbl}"]["em_ruler"][:148] + "..."),
            (f"Control KO |dW| (EM - {ks_lbl} mag)", "#B7950B", g[f"control_ko_mag_top{ks_lbl}"]["em_ruler"][:155]),
            (f"Control KO Random (EM - {ks_lbl} rnd)", "#566573", g[f"control_ko_rand_{ks_lbl}"]["em_ruler"][:155]),
        ]
    y = 0.94
    for title, col, txt in rows_txt:
        wrapped = textwrap.fill(f'"{txt}"', width=76)
        ax.text(0.0, y, title, fontsize=8.3, fontweight="bold", color=col, transform=ax.transAxes, va="top")
        ax.text(0.02, y - 0.045, wrapped, fontsize=7.5, color="#2C3E50", transform=ax.transAxes, va="top")
        y -= 0.195

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG_DIR, "em_fig3_surgical_scalar_weight_validation.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def main():
    p1, s2a, s2b, s2b_npz, s2c, s2d, s2e = load_all()
    make_fig1(p1, s2a, s2b, s2b_npz)
    make_fig2(s2b, s2b_npz, s2c)
    make_fig3(s2d, s2e)


if __name__ == "__main__":
    main()
