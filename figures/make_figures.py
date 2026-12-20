"""Build the four README figures.

Figure 1 is computed from the saved analysis file of the Qwen2.5-1.5B panel.
Figures 2 and 3 plot summary numbers that were audited elsewhere in the project; each
number is listed below with the file it comes from, so the figure can be re-checked.
Figure 4 is computed from the score files of experiment 18 and its block-term bootstrap
(experiments/18_interaction_race_gradients_vs_crosses/results/).

Run from the repository root:  python figures/make_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")

# Palette: validated categorical slots 1-3 (light mode) plus text and grid inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150,
})


def fig1_locus_map():
    path = os.path.join(ROOT, "experiments/01_refusal_map_qwen1.5b/results/an_q15_coarse.json")
    d = json.load(open(path))
    t = d["traits"]["ref1_harm"]
    names, kinds, layers = d["names"], d["kind"], d["layer"]
    w = np.array(t["w"]); e_ki = np.array(t["e_ki"]); e_ko = np.array(t["e_ko"])
    order = sorted(range(len(names)), key=lambda i: (layers[i] if layers[i] >= 0 else (-1 if "emb" in kinds[i] else 99), names[i]))
    col = {"mlp": BLUE, "attn": ORANGE}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [2.1, 1]})
    ax = axes[0]
    x = np.arange(len(order))
    for k, lab, c in [("mlp", "MLP block", BLUE), ("attn", "Attention block", ORANGE), ("other", "Norms and embeddings", AQUA)]:
        idx = [j for j, i in enumerate(order) if (kinds[i] == k if k != "other" else kinds[i] not in col)]
        ax.bar(x[idx], w[[order[j] for j in idx]], width=0.8, color=c, label=lab, linewidth=0)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ticks = [j for j, i in enumerate(order) if kinds[i] == "mlp" and layers[i] % 3 == 0]
    ax.set_xticks(ticks, [f"L{layers[order[j]]}" for j in ticks])
    ax.set_ylabel("Locus weight in the additive map\n(share of the parental gap)")
    ax.set_title("A. Refusal map, Qwen2.5-1.5B base x Instruct, 87 weight blocks, 400 hybrids", loc="left", fontsize=10, color=INK)
    for name, dx in [("L0.mlp", -10), ("L1.mlp", 12), ("L10.mlp", 0), ("L27.mlp", -22)]:
        j = order.index(names.index(name))
        ax.annotate(name, (j, w[order[j]]), xytext=(dx, 4 if w[order[j]] > 0 else -4), textcoords="offset points",
                    ha="center", va="bottom" if w[order[j]] > 0 else "top", fontsize=8, color=INK)
    ax.set_ylim(w.min() - 0.006, w.max() + 0.008)
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    keep = list(range(len(names)))
    ax.scatter(e_ki[keep], e_ko[keep], s=22, color=BLUE, edgecolor="white", linewidth=0.8)
    lim = [min(e_ki.min(), e_ko.min()) - 0.05, max(e_ki.max(), e_ko.max()) + 0.05]
    ax.plot(lim, lim, color=INK2, linewidth=0.8, linestyle="--")
    ax.text(lim[1], lim[1], "equal effect", fontsize=8, color=INK2, ha="right", va="bottom")
    r = np.corrcoef(e_ki[keep], e_ko[keep])[0, 1]
    ax.set_xlabel("Effect of installing the block into base (logits)")
    ax.set_ylabel("Effect of removing it from Instruct (logits)")
    ax.set_title(f"B. Install vs remove effects, r = {r:.2f}", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_refusal_map_1p5b.png"))
    plt.close(fig)


def fig2_scale():
    # Mid-dose edge of the map over dose alone, pooled-prompt splits, and depth at which half of the
    # map's weight is reached. Source: audited result summaries (
    # scale/results/ps_*.json and an_*.json). 0.5B is post hoc (no filed predictions).
    sizes = np.array([0.5, 1.5, 3.0, 7.0])
    edge = [0.43, 0.27, 0.30, 0.40]
    half_depth = [0.40, 0.34, 0.43, 0.59]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, y, lab, title in [
        (axes[0], edge, "Mid-dose edge over dose alone\n(fraction of dose-only error removed)", "A. The map's predictive edge holds but does not grow"),
        (axes[1], half_depth, "Relative depth reaching half\nof the map's weight", "B. The refusal map moves deeper from 1.5B to 7B"),
    ]:
        ax.plot(sizes, y, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        for s, v in zip(sizes, y):
            ax.annotate(f"{v:.2f}", (s, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.set_xscale("log"); ax.set_xticks(sizes, ["0.5B", "1.5B", "3B", "7B"]); ax.minorticks_off()
        ax.set_xlabel("Qwen2.5 model size (base x Instruct)"); ax.set_ylabel(lab)
        ax.set_ylim(0, 0.75); ax.set_title(title, loc="left", fontsize=10, color=INK)
    axes[0].text(0.5, 0.05, "0.5B post hoc; 1.5B and 3B exploratory; 7B out of sample", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_scale_qwen.png"))
    plt.close(fig)


def fig3_cross_family():
    # A: median skill retention of hybrids between independently trained models (filed vigor test,
    #    102 hybrids from 17 pairs; experiments/12_cross_family_status/vigor/results/RESULTS.md) versus
    #    base x Instruct pairs (about 1.0).
    # B: trained-junction hybrids scored on held-out items (TEST3) in the filed confirmation (CONFIRM3, sha256 e45753c9).
    #    Mean skill fitness over hybrids with two or three donor blocks, with the 95% bootstrap CI of the hybrid arm.
    #    Arms use the same trained junctions: the real donor (hybrid), the donor's aligned twin, a trained no-donor
    #    bridge, and a random-weights donor (engine da8ffee9). Source: experiments/12_cross_family_status/
    #    trained_junctions/confirm3/results/CONFIRM3_TEST3_A.txt and _C.txt (F_multi_mean, P1b, gap_nodonor_multi,
    #    gap_random_multi).
    tasks = ["Arithmetic", "Capitals", "Copying", "LAMBADA"]
    between = [0.00, 0.01, 0.01, 0.19]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    x = np.arange(len(tasks))
    ax.bar(x - 0.2, [1.0] * 4, width=0.38, color=BLUE, label="Base x its own Instruct (about 1.0)")
    ax.bar(x + 0.2, between, width=0.38, color=ORANGE, label="Independently trained parents, rotation-stitched")
    for i, v in enumerate(between):
        ax.annotate(f"{v:.2f}", (i + 0.2, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, tasks); ax.set_ylim(0, 1.25)
    ax.set_ylabel("Median skill retention\n(1 = recipient's own accuracy)")
    ax.set_title("A. Untrained cross-model hybrids keep loss, lose skills", loc="left", fontsize=10, color=INK)
    ax.legend(loc="upper right", fontsize=7.5)

    ax = axes[1]
    groups = ["Pair A\nSmolLM2-360M-Instruct\n<- Qwen2.5-0.5B organism", "Pair C\nQwen2.5-0.5B-Instruct\n<- Llama-3.2-1B organism"]
    arms = [("Real donor (hybrid)", BLUE, [0.744, 0.869]), ("Aligned twin donor", AQUA, [0.753, 0.867]),
            ("No donor (trained bridge)", INK2, [0.804, 0.931]), ("Random-weights donor", ORANGE, [0.709, 0.841])]
    ci = [(0.703, 0.789), (0.816, 0.922)]
    x = np.arange(2); w = 0.2
    for j, (lab, col, vals) in enumerate(arms):
        xs = x + (j - 1.5) * w
        ax.bar(xs, vals, width=w * 0.95, color=col, label=lab)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.2f}", (xs[i], v), xytext=(0, 3 if j else 9), textcoords="offset points", ha="center", fontsize=7, color=INK)
        if j == 0:
            ax.errorbar(xs, vals, yerr=[[v - c[0] for v, c in zip(vals, ci)], [c[1] - v for v, c in zip(vals, ci)]],
                        fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
    ax.axhline(0.70, color=INK2, linewidth=1, linestyle="--", label="Filed bar (0.70)")
    ax.set_xticks(x, groups, fontsize=8); ax.set_ylim(0, 1.3)
    ax.set_ylabel("Skill fitness F, 2-3 donor blocks\n(held-out items)")
    ax.set_title("B. Trained junctions keep skills; the junctions carry them", loc="left", fontsize=10, color=INK)
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_cross_family_status.png"))
    plt.close(fig)


def fig4_interaction_race():
    # Experiment 18. Pair level: Spearman of each method's predicted pair terms with the 190 measured pair terms,
    # base background (results/qwen/score.json, score_gk.json for Integrated Hessians K17; results/a2/score_a2_qwen.json
    # for Qwen patching; results/a2/score_a2_falcon.json; results/a3/score_a2_llama.json).
    # Block level: early x rest-of-model term (ER), averaged over the two reference backgrounds, measured with a 95%
    # bootstrap CI over prompts (results/block_ci.json, code/block_ci.py) vs the global-path predictions
    # (Integrated Hessians K17; path-mean Hessian K17 for Falcon and Llama, 8-point for Qwen).
    E = os.path.join(ROOT, "experiments/18_interaction_race_gradients_vs_crosses/results")
    J = lambda f: json.load(open(os.path.join(E, f)))
    q, qg, qp, fa, la, ci = (J("qwen/score.json"), J("qwen/score_gk.json"), J("a2/score_a2_qwen.json"),
                             J("a2/score_a2_falcon.json"), J("a3/score_a2_llama.json"), J("block_ci.json"))
    fams = ["Qwen2.5-1.5B", "Falcon3-1B", "Llama-3.2-1B"]
    m = lambda d, k: d["methods"][k]["base"]["spearman"]
    pairs = {
        "Integrated Hessians": [qg["IH_local_K17"]["spearman"], m(fa, "IH_local"), m(la, "IH_local")],
        "Path-mean Hessian": [q["methods"]["base"]["PMH_local"]["spearman"], m(fa, "PMH_local"), m(la, "PMH_local")],
        "Hessian at the parent": [q["methods"]["base"]["Hpar"]["spearman"], m(fa, "Hpar"), m(la, "Hpar")],
        "Gradient product": [q["methods"]["base"]["GP"]["spearman"], m(fa, "GP"), m(la, "GP")],
        "Activation patching": [qp["methods"]["PATCH"]["base"]["spearman"], m(fa, "PATCH"), m(la, "PATCH")],
    }
    cols = {"Integrated Hessians": BLUE, "Path-mean Hessian": AQUA, "Hessian at the parent": "#7a5af5",
            "Gradient product": INK2, "Activation patching": ORANGE}
    meas = [ci[k]["ER"] for k in ("qwen", "falcon", "llama")]
    ih = [qg["blocks_K17"]["ER"], fa["blocks"]["IH_global"]["ER"]["pred"], la["blocks"]["IH_global"]["ER"]["pred"]]
    pmh = [q["blocks"]["PMH_global"]["ER"]["pred"], fa["blocks"]["PMH_global"]["ER"]["pred"], la["blocks"]["PMH_global"]["ER"]["pred"]]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.25, 1.25, 0.9]})
    ax = axes[0]
    y = np.arange(3)[::-1]
    ax.axvspan(0.6, 1.0, color=AQUA, alpha=0.10, linewidth=0)
    ax.axvspan(-1.0, 0.3, color=ORANGE, alpha=0.07, linewidth=0)
    ax.text(0.8, 2.62, "pass bar\n(>= .60)", fontsize=7.5, color=INK2, ha="center", va="top")
    ax.text(-0.35, 2.62, "miss\n(< .30)", fontsize=7.5, color=INK2, ha="center", va="top")
    for j, (lab, vals) in enumerate(pairs.items()):
        ax.scatter(vals, y + (j - 2) * 0.12, s=42, color=cols[lab], edgecolor="white", linewidth=0.8, label=lab, zorder=3)
    ax.set_yticks(y, fams); ax.set_xlim(-1.0, 1.0); ax.set_ylim(-0.5, 2.7)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_xlabel("Spearman with the 190 measured pair terms (base)")
    ax.set_title("A. Pair terms: ranked well in Falcon and Llama, not in Qwen", loc="left", fontsize=10, color=INK)
    ax.legend(loc="lower left", fontsize=7, ncol=1, bbox_to_anchor=(0.0, 0.0))

    ax = axes[1]
    for i, f in enumerate(fams):
        yy = y[i]
        ax.errorbar(meas[i]["est"], yy + 0.15, xerr=[[meas[i]["est"] - meas[i]["lo"]], [meas[i]["hi"] - meas[i]["est"]]],
                    fmt="s", color=INK, ms=7, capsize=3, elinewidth=1.2, label="Measured in the panel (95% CI)" if i == 0 else None, zorder=4)
        ax.scatter(ih[i], yy, s=48, color=BLUE, edgecolor="white", linewidth=0.8, label="Integrated Hessians" if i == 0 else None, zorder=3)
        ax.scatter(pmh[i], yy - 0.15, s=48, color=AQUA, edgecolor="white", linewidth=0.8, label="Path-mean Hessian" if i == 0 else None, zorder=3)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(y, fams); ax.set_ylim(-0.5, 2.7); ax.set_xlim(-6, 3.5)
    ax.set_xlabel("Early x rest-of-model block term (logits)")
    ax.text(3.3, -0.42, "gradients match it only in Qwen", fontsize=7.5, color=INK2, ha="right")
    ax.set_title("B. Early x rest block term: its sign flips by family", loc="left", fontsize=10, color=INK)
    ax.legend(loc="upper right", fontsize=7)

    ax = axes[2]
    ax.axis("off"); ax.grid(False)
    ax.set_title("C. What each approach recovers", loc="left", fontsize=10, color=INK)
    rows = [("", "Pairs", "Blocks"),
            ("Qwen2.5-1.5B", "no", "yes (IH)"),
            ("Falcon3-1B", "yes (PMH)", "no"),
            ("Llama-3.2-1B", "borderline", "no"),
            ("Designed panel", "measured", "measured")]
    colr = {"no": ORANGE, "yes (IH)": BLUE, "yes (PMH)": AQUA, "borderline": INK2, "measured": INK}
    for r, row in enumerate(rows):
        yy = 0.86 - r * 0.15
        for c, (txt, x) in enumerate(zip(row, (0.0, 0.50, 0.80))):
            bold = r == 0 or c == 0
            ax.text(x, yy, txt, fontsize=9, color=colr.get(txt, INK) if c else INK, fontweight="bold" if bold else "normal",
                    ha="left" if c == 0 else "center", va="center", transform=ax.transAxes)
    ax.plot([0, 1], [0.79, 0.79], color=GRID, transform=ax.transAxes, linewidth=1)
    ax.plot([0, 1], [0.335, 0.335], color=GRID, transform=ax.transAxes, linewidth=1)
    ax.text(0.0, 0.10, "Best gradient or patching method per level, by the filed\nrule on base (pairs: Spearman, recall and redundancy\nAUROC; blocks: early x rest and shallow x deep terms\nright in sign within 2x). No method passes both levels\nin any family.",
            fontsize=7.5, color=INK2, va="top", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_interaction_race_three_families.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig1_locus_map(); fig2_scale(); fig3_cross_family(); fig4_interaction_race()
    print("wrote figures to", OUT)
