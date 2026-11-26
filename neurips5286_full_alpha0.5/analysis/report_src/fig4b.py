import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, json
R = json.load(open("data.json")); W = R["WINS"]; M = R["M"]
C = ["#E8892B", "#D62728", "#1F5FBF", "#2CA02C", "#7B3FA0"]; H = ["", "//", "", "", ""]
plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.6, "font.family": "DejaVu Sans"})
keys = list(W); fig, ax = plt.subplots(2, 4, figsize=(15, 7.6))
for r, (sk, name) in enumerate([("savg", "256 subsets (L2-L6)"), ("favg", "Full 5,286 (L3-L10)")]):
    for c, k in enumerate(keys):
        a = ax[r, c]; v = np.array(W[k][sk]); x = np.arange(5)
        b = a.bar(x, v, color=C, edgecolor="black", linewidth=1.4, width=0.72, zorder=3)
        best = int(v.argmax()); b[best].set_linewidth(2.8)
        lo, hi = v.min(), v.max(); pad = (hi - lo) * 0.6 + 1e-4
        a.set_ylim(max(0, lo - pad * 1.6), hi + pad)
        for i, y in enumerate(v): a.text(i, y + pad * 0.12, f"{y:.4f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold" if i == best else "normal")
        a.set_xticks([]); a.set_title(f"{k}\n{name}", fontweight="bold", fontsize=10, pad=8)
        a.grid(axis="y", ls=":", lw=0.8, color="#9AA7B8", zorder=0); a.tick_params(width=1.4)
        for s in a.spines.values(): s.set_edgecolor("black")
hd = [plt.Rectangle((0, 0), 1, 1, facecolor=C[i], edgecolor="black", linewidth=1.3) for i in range(5)]
fig.legend(hd, M, loc="lower center", ncol=5, frameon=True, edgecolor="black", fontsize=10.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=2.0, w_pad=1.6)
fig.savefig("fig_averages.png", dpi=900); print("ok")
