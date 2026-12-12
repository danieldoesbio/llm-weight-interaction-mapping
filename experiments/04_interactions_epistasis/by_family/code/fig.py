import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fam = [("qwen", "Qwen2.5-1.5B (28 layers)", 28), ("falcon", "Falcon3-1B (18)", 18), ("olmo", "OLMo-2-1B (16)", 16), ("smol", "SmolLM2-1.7B (24), out of sample", 24)]
B, O, T2, GR = "#257de0", "#f47230", "#5f5f5f", "#e3e3e3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555"})
fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
for ax, (n, title, L) in zip(axs, fam):
    rows = json.load(open(f"out/{n}_pooled_curve.json"))
    x = [(r["c"] + 1) / L for r in rows]
    ax.axhline(0, color="#9c9c9c", lw=0.8)
    ax.fill_between(x, [r["own_ci"][0] for r in rows], [r["own_ci"][1] for r in rows], color=B, alpha=0.15, lw=0)
    ax.plot(x, [r["own"] for r in rows], color=B, lw=2, marker="o", ms=3, label="refusal log-odds (as measured)")
    ax.plot(x, [r["fixed"] for r in rows], color=O, lw=2, ls="--", label="final-norm scale held fixed")
    ax.set_title(title, fontsize=9.5, color="#222", loc="left")
    ax.grid(axis="y", color=GR, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_xlabel("cut depth (fraction of layers in the early block)")
    pk = max(rows, key=lambda r: r["own"]); ax.annotate(f"peak {pk['own']:.2f}", ((pk["c"] + 1) / L, pk["own"]), xytext=(4, 6), textcoords="offset points", fontsize=8, color="#333")
axs[0].set_ylabel("early x late interaction\n(fraction of parental gap)")
axs[1].annotate("prior test\n(cut 6)", (7 / 18, -0.09), xytext=(12, -30), textcoords="offset points", fontsize=8, color="#333", arrowprops=dict(arrowstyle="-", color="#777", lw=0.7))
axs[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Early x late refusal epistasis by cut depth, four base x instruct pairs (harmful prompts, 80 per point, 95% bootstrap band)", x=0.01, ha="left", fontsize=10.5, color="#222")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig("/mnt/project-files/epifamily/figures/fig_cut_sweep.png", dpi=180)
