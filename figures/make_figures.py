"""Build the three README figures.

Figure 1 is computed from the saved analysis file of the Qwen2.5-1.5B panel.
Figures 2 and 3 plot summary numbers that were audited elsewhere in the project; each
number is listed below with the file it comes from, so the figure can be re-checked.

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
    # map's weight is reached. Source: paperreview/v4/manuscript_v4.md, Results F (audited numbers:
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
    # B: trained-junction hybrids, MacBook checkpoints scored on the harder dev item set (TEST2), from the
    #    fitness-rescue run log (pair A at 6,900 of 8,000 steps, pair C at 5,000 of 8,000). Dev items only;
    #    the confirmation run on held-out items has not been scored.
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
    single = [0.869, 0.917]; multi = [0.788, 0.838]
    x = np.arange(2)
    ax.bar(x - 0.2, single, width=0.38, color=BLUE, label="One donor block")
    ax.bar(x + 0.2, multi, width=0.38, color=AQUA, label="Two or three donor blocks")
    for i in range(2):
        for dx, v in [(-0.2, single[i]), (0.2, multi[i])]:
            ax.annotate(f"{v:.2f}", (i + dx, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.axhline(0.70, color=INK2, linewidth=1, linestyle="--", label="Current gate (0.70)")
    ax.axhline(0.80, color=INK2, linewidth=0.8, linestyle=":", label="Original bar (0.80)")
    ax.set_xticks(x, groups, fontsize=8); ax.set_ylim(0, 1.3)
    ax.set_ylabel("Skill fitness F (dev items)")
    ax.set_title("B. Trained junctions: close, not confirmed", loc="left", fontsize=10, color=INK)
    ax.legend(loc="upper left", fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_cross_family_status.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig1_locus_map(); fig2_scale(); fig3_cross_family()
    print("wrote figures to", OUT)
