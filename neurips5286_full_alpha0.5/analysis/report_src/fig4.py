import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from data import *
C = ["#E8892B", "#D62728", "#1F5FBF", "#2CA02C", "#7B3FA0"]; MK = ["s", "o", "^", "D", "v"]
plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.6, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(2, 2, figsize=(12, 8.2))
panels = [(0, 0, S_LV, S_SIR, "(a) 256-paper subsets: Prof. Chang's metric", "Metric (higher is better)", S_SD),
          (0, 1, F_LV, F_SIR, "(b) Full 5,286 papers: Prof. Chang's metric", "Metric (higher is better)", None),
          (1, 0, S_LV, S_EXC, "(c) 256-paper subsets: metric minus shuffled", "Excess over shuffled", None),
          (1, 1, F_LV, F_EXC, "(d) Full 5,286 papers: metric minus shuffled", "Excess over shuffled", None)]
for r, c, lv, Y, title, yl, sd in panels:
    a = ax[r, c]; Y = np.array(Y); x = np.arange(len(lv))
    for j in range(5):
        a.plot(x, Y[:, j], color=C[j], marker=MK[j], lw=2.2, ms=7, mec="black", mew=1.1, label=M[j], zorder=3)
    lo, hi = Y.min(), Y.max(); pad = (hi - lo) * 0.15
    a.set_ylim(lo - pad, hi + pad); a.set_xlim(-0.4, len(lv) - 0.6)
    a.set_xticks(x); a.set_xticklabels(lv, rotation=30 if len(lv) > 5 else 0, ha="right" if len(lv) > 5 else "center")
    a.set_title(title, fontweight="bold", pad=10); a.set_ylabel(yl, labelpad=8); a.set_xlabel("Tree level (number of clusters)", labelpad=8)
    a.grid(axis="y", ls=":", lw=0.8, color="#9AA7B8"); a.tick_params(width=1.4)
    for s in a.spines.values(): s.set_edgecolor("black")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=True, edgecolor="black", fontsize=10.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=2.2, w_pad=2.5)
fig.savefig("fig_baselines_new_metric.png", dpi=900); print("ok")
