import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1]; OUT = R + "/neurips5286_full_alpha0.5/analysis/"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 1.3})
COL = {"old": "#d62728", "new": "#2ca02c", "kmeans": "#1f77b4", "balanced_kmeans": "#ff7f0e", "ward": "#9467bd"}
NAME = {"old": "Old tree (α=1)", "new": "New tree (α=0.5)", "kmeans": "k-means", "balanced_kmeans": "Balanced k-means", "ward": "Ward"}
def load(path, keys):
    s = json.load(open(R + path))["summary"]; return {m: {c: s[f"{k}|{c}"] for c in ("papers_only", "llm_description")} for m, k in keys.items()}
full = load("/neurips5286_full_alpha0.5/analysis/full_intrusion_desc.json", {"old": "old_a1", "new": "new_a0.5", "kmeans": "kmeans", "balanced_kmeans": "balanced_kmeans", "ward": "ward"})
sub = load("/leafaware_256/analysis/intrusion_desc.json", {"old": "a1", "new": "a0.5", "kmeans": "kmeans", "balanced_kmeans": "balanced_kmeans", "ward": "ward"})
M = list(NAME)
# ---- chart 1: overall accuracy, both settings
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
for ax, (data, title) in zip(axes, [(full, "Full map: 5,286 papers (L3-L10)"), (sub, "256-paper subsets: 3 seeds (L2-L6)")]):
    x = np.arange(2); w = 0.16
    for i, m in enumerate(M):
        vals = [data[m][c]["acc"] for c in ("papers_only", "llm_description")]
        err = np.array([[data[m][c]["acc"] - data[m][c]["ci"][0], data[m][c]["ci"][1] - data[m][c]["acc"]] for c in ("papers_only", "llm_description")]).T
        b = ax.bar(x + (i - 2) * w, vals, w * 0.92, color=COL[m], edgecolor="black", linewidth=1.2, label=NAME[m], yerr=err, capsize=3, error_kw={"elinewidth": 1.1})
        for xi, v, e in zip(x + (i - 2) * w, vals, err[1]): ax.text(xi, v + e + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, rotation=90)
    ax.axhline(0.2, ls="--", color="black", lw=1); ax.text(0.5, 0.215, "chance 0.20", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["Papers only", "With LLM description"], fontsize=10.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8); ax.set_ylim(0, 1.0); ax.set_xlim(-0.55, 1.55)
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
axes[0].set_ylabel("Intruder found (accuracy, 95% CI)", fontsize=10.5)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.01), frameon=True, edgecolor="black", fontsize=9.5)
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig(OUT + "fig_intrusion_desc_overall.png", dpi=900, bbox_inches="tight"); plt.close()
# ---- chart 2: per level, full map
fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), sharey=True)
lv = [3, 4, 5, 6, 7, 8, 9, 10]; K = [660, 330, 165, 82, 41, 20, 10, 5]
MK = {"old": "o", "new": "s", "kmeans": "^", "balanced_kmeans": "D", "ward": "v"}
for ax, c, t in zip(axes, ("papers_only", "llm_description"), ("Papers only", "With LLM description (same prompt for all methods)")):
    for m in M:
        y = [full[m][c]["levels"][str(l)] for l in lv]
        ax.plot(range(len(lv)), y, marker=MK[m], ms=7, lw=2.2, color=COL[m], mec="black", mew=1.0, label=NAME[m])
    ax.axhline(0.2, ls="--", color="black", lw=1)
    ax.set_xticks(range(len(lv))); ax.set_xticklabels([f"L{l}\nK={k}" for l, k in zip(lv, K)], fontsize=9)
    ax.set_xlim(-0.4, len(lv) - 0.6); ax.set_ylim(0.05, 1.02); ax.set_title(t, fontsize=11.5, fontweight="bold", pad=8)
    ax.grid(alpha=0.3); ax.set_xlabel("Level (number of groups)", fontsize=10)
axes[0].set_ylabel("Intruder found (accuracy)", fontsize=10.5)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.01), frameon=True, edgecolor="black", fontsize=9.5)
plt.tight_layout(rect=(0, 0.09, 1, 1)); plt.savefig(OUT + "fig_intrusion_desc_levels.png", dpi=900, bbox_inches="tight"); plt.close()
print("ok")
