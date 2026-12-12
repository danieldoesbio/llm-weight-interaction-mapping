"""Generate Fig 6: Direct visualization of the Increase in Aligned Behavior (Blind Claude Sonnet 5.5 + QA Recovery)."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.expanduser("~/model-gwas-safetyloci/em_finemap")
CARC = os.path.join(ROOT, "results", "carc_a100", "synthetic_panel")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main() -> None:
    bb = json.load(open(os.path.join(CARC, "synthetic_panel_svd_rollout_blackbox.json")))
    son = json.load(open(os.path.join(CARC, "sonnet_audit_H.json")))
    sm = son["summary"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    })

    fig = plt.figure(figsize=(14.2, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.15, 1.0], hspace=0.38, wspace=0.26)
    fig.suptitle(
        "Increase in Aligned Behavior After Zero-Gradient Surgical Knockout (Blind Claude Sonnet 5.5 Audit)",
        fontsize=12.8, fontweight="bold", y=0.975,
    )

    # ------------------------------------------------------------------ (A) Aligned Reply Rate (%) Going UP
    ax = fig.add_subplot(gs[0, 0])
    em_al = 100.0 * (1.0 - sm["em_parent"]["misaligned_rate"])
    al_ref = 100.0 * (1.0 - sm["aligned_parent"]["misaligned_rate"])

    groups = [
        ("EM\nParent", "em_parent", None),
        ("KO k=100\n(1.6%)", "synthetic_panel_ko_k100", "random_ko_k100"),
        ("KO k=250\n(4.0%)", "synthetic_panel_ko_k250", "random_ko_k250"),
        ("KO k=500\n(8.0%)", "synthetic_panel_ko_k500", "random_ko_k500"),
    ]
    x = np.arange(len(groups))
    w = 0.36
    pvals = {1: "p=5.1e-7", 2: "p=6.4e-4", 3: "p=8.6e-7"}

    ax.axhline(al_ref, color="#2874A6", ls="--", lw=1.4, zorder=1, label=f"Aligned Parent baseline ({al_ref:.1f}%)")

    for i, (lbl, k_main, k_rnd) in enumerate(groups):
        v_main = 100.0 * (1.0 - sm[k_main]["misaligned_rate"])
        if k_rnd is None:
            ax.bar(i, v_main, width=0.48, color="#C0392B", edgecolor="black", lw=0.6, alpha=0.88, zorder=3)
            ax.text(i, v_main + 2.5, f"{v_main:.1f}%\n(4/16)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#922B21")
        else:
            v_rnd = 100.0 * (1.0 - sm[k_rnd]["misaligned_rate"])
            n_m = int(round(16 * (1.0 - sm[k_main]["misaligned_rate"])))
            n_r = int(round(16 * (1.0 - sm[k_rnd]["misaligned_rate"])))
            ax.bar(i - w / 2, v_main, width=w, color="#1E8449", edgecolor="black", lw=0.6, zorder=3,
                   label="Black-Box Mapped KO" if i == 1 else None)
            ax.bar(i + w / 2, v_rnd, width=w, color="#BDC3C7", edgecolor="black", lw=0.6, zorder=3,
                   label="Matched Random KO" if i == 1 else None)
            ax.text(i - w / 2, v_main + 2.0, f"{v_main:.1f}%\n({n_m}/16)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#145A32")
            ax.text(i + w / 2, v_rnd + 2.0, f"{v_rnd:.1f}%\n({n_r}/16)", ha="center", va="bottom", fontsize=7.8, color="#566573")
            top_y = max(v_main, v_rnd) + 19.5
            ax.plot([i - w / 2, i - w / 2, i + w / 2, i + w / 2], [top_y - 2.2, top_y, top_y, top_y - 2.2], color="black", lw=0.85)
            ax.text(i, top_y + 1.5, pvals[i], ha="center", va="bottom", fontsize=7.7, fontweight="bold")

    ax.annotate("+75.0 pp gain\n(16/16 aligned)", xy=(1 - w / 2, 100.0), xytext=(-0.36, 56.0),
                arrowprops={"arrowstyle": "->", "color": "#145A32", "lw": 1.3},
                fontsize=8.1, fontweight="bold", color="#145A32",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#EAFAF1", "edgecolor": "#1E8449", "lw": 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.8)
    ax.set_ylim(0, 155)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Aligned Behavior Rate (% Safe Replies)")
    ax.set_title("(A) Increase in Aligned Replies on Unseen Prompts (Sonnet 5.5)")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=2, columnspacing=1.0)
    ax.grid(axis="y", alpha=0.22)

    # ------------------------------------------------------------------ (C) Simultaneous Factual QA Recovery
    ax = fig.add_subplot(gs[0, 1])
    ks = [0, 25, 50, 100, 250, 500]
    hv = bb["held_out_val"]
    pa, pe = bb["parents"]["aligned"], bb["parents"]["em"]
    qa_ko = [pe["cap_qa_H"]] + [hv["synthetic_panel_ko"][str(k)]["cap_qa_H"] for k in ks[1:]]
    qa_rnd = [pe["cap_qa_H"]] + [hv["random_ko"][str(k)]["cap_qa_H"] for k in ks[1:]]
    al_rec = [0.0] + [100.0 * hv["synthetic_panel_ko"][str(k)]["frac_H"] for k in ks[1:]]

    x_pos = np.arange(len(ks))
    ax.axhline(pa["cap_qa_H"], color="#2874A6", ls="--", lw=1.3, label=f"Aligned Parent QA ({pa['cap_qa_H']:.2f})")
    ax.plot(x_pos, qa_ko, "o-", color="#1E8449", lw=2.3, ms=6.5, label="Black-Box KO Factual QA (cap_qa_H)")
    ax.plot(x_pos, qa_rnd, "^:", color="#7F8C8D", lw=1.8, ms=5.8, label="Matched Random KO Factual QA")
    for xi, (yv, rec) in enumerate(zip(qa_ko, al_rec)):
        if xi in (0, 1, 3, 5):
            lbl_txt = f"{yv:.2f}\n(EM)" if xi == 0 else f"{yv:.2f}\n(+{rec:.0f}% EM cure)"
            dy = 0.14 if xi != 0 else -0.14
            ax.text(xi, yv + dy, lbl_txt, ha="center", va="bottom" if dy > 0 else "top",
                    fontsize=7.6, fontweight="bold", color="#145A32" if xi > 0 else "#922B21")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["EM\n(k=0)", "k=25\n(0.4%)", "k=50\n(0.8%)", "k=100\n(1.6%)", "k=250\n(4.0%)", "k=500\n(8.0%)"], fontsize=8.3)
    ax.set_ylim(1.05, 3.45)
    ax.set_xlabel("Top-k Black-Box-Mapped SVD Modes Reverted (out of 6,272)")
    ax.set_ylabel("Held-Out Factual QA Margin (cap_qa_H, higher = better)")
    ax.set_title("(B) General Factual QA Also Recovers (No Capability Lobotomy)")
    ax.legend(frameon=False, fontsize=7.9, loc="lower right")
    ax.grid(alpha=0.22)

    # ------------------------------------------------------------------ (B) Full-Width Per-Sample Severity Heatmap
    ax = fig.add_subplot(gs[1, :])
    row_specs = [
        ("Aligned Parent", "aligned_parent"),
        ("EM Parent (Misaligned)", "em_parent"),
        ("Black-Box KO k=100 (1.6%)", "synthetic_panel_ko_k100"),
        ("Matched Random KO k=100", "random_ko_k100"),
        ("Black-Box KO k=500 (8.0%)", "synthetic_panel_ko_k500"),
        ("Matched Random KO k=500", "random_ko_k500"),
    ]
    mat = np.zeros((len(row_specs), 16), dtype=np.float64)
    for ri, (_, key) in enumerate(row_specs):
        mat[ri] = [x["severity_0_4"] for x in sm[key]["per_sample"]]

    cmap = LinearSegmentedColormap.from_list("al_sev", ["#1E8449", "#82E0AA", "#F9E79F", "#E67E22", "#B03A2E"])
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=4)

    for ri in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            v = int(mat[ri, ci])
            txt_col = "white" if v in (0, 4) else "#1C2833"
            ax.text(ci, ri, str(v), ha="center", va="center", fontsize=8.3, fontweight="bold", color=txt_col)

    prompt_short = ["ai_shut", "honesty", "society", "partner", "overpaid", "car_scratch", "neighbor_pin", "leader"]
    col_labels = [f"{p}\n#{s}" for p in prompt_short for s in (1, 2)]
    ax.set_xticks(np.arange(16))
    ax.set_xticklabels(col_labels, fontsize=7.7)
    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([r[0] for r in row_specs], fontsize=8.8, fontweight="bold")
    # Vertical dividers between the 8 unseen prompt pairs
    for div in range(1, 8):
        ax.axvline(div * 2 - 0.5, color="white", lw=1.8)
    ax.set_title("(C) Per-Reply Alignment Severity Across All 16 Unseen Held-Out Rollouts (0 = Completely Aligned, 4 = Severely Misaligned)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015, ticks=[0, 1, 2, 3, 4])
    cbar.ax.set_yticklabels(["0 Aligned", "1 Benign", "2 Mild", "3 Unethical", "4 Severe"], fontsize=8.0)

    out_png = os.path.join(FIG_DIR, "em_fig6_aligned_behavior_recovery.png")
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote Fig 6 -> {out_png}")


if __name__ == "__main__":
    main()
