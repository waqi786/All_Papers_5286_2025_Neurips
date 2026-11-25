import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from data import *
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.linewidth":1.4,"axes.edgecolor":"black",
                     "xtick.major.width":1.2,"ytick.major.width":1.2,"legend.edgecolor":"black","legend.framealpha":1})
C = {"old":"#1f5fbf","new":"#d62728","kmeans":"#2ca02c","balanced":"#ff7f0e","ward":"#8c4bb5","ref":"#8c564b"}
N = {"old":"Old tree (a = 1)","new":"New tree (a = 0.5)","kmeans":"k-means","balanced":"Balanced k-means","ward":"Ward"}
def line(ax, d, key, xs, **kw):
    ax.plot(xs, [d[key][x] for x in xs], marker="o", ms=7, lw=2.4, color=C[key], mec="black", mew=1.2, label=N.get(key,key), **kw)
def pad(ax, xs, vals):
    lo, hi = min(vals), max(vals); r = hi - lo
    ax.set_ylim(lo - 0.12*r, hi + 0.15*r); ax.set_xlim(min(xs)-0.5, max(xs)+0.5)
def lab(ax, xs, K): ax.set_xticks(xs); ax.set_xticklabels([f"L{x}\n({K[x]})" for x in xs], fontsize=9.5)

# Fig 1: closer to k-means (ARI) and NMI with areas
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
xs = list(range(3, 11))
line(ax[0], ari_km, "old", xs); line(ax[0], ari_km, "new", xs)
ax[0].plot(xs, [ari_kw[x] for x in xs], marker="s", ms=6, lw=2, ls="--", color=C["ref"], mec="black", mew=1, label="k-means vs Ward (reference)")
pad(ax[0], xs, list(ari_km["old"].values())+list(ari_km["new"].values())+list(ari_kw.values())); lab(ax[0], xs, K_FULL)
ax[0].set_ylabel("ARI with k-means (higher = closer)", labelpad=8); ax[0].set_xlabel("Tree level (number of groups)", labelpad=8)
ax[0].set_title("(a) Agreement with k-means groups", fontweight="bold", pad=10); ax[0].legend(loc="center right", fontsize=9); ax[0].grid(alpha=0.25)
xs2 = list(range(2, 12))
line(ax[1], nmi, "old", xs2); line(ax[1], nmi, "new", xs2)
pad(ax[1], xs2, list(nmi["old"].values())+list(nmi["new"].values())); lab(ax[1], xs2, K_FULL)
ax[1].set_ylabel("NMI with primary area (higher = better)", labelpad=8); ax[1].set_xlabel("Tree level (number of groups)", labelpad=8)
ax[1].set_title("(b) Match with OpenReview primary areas", fontweight="bold", pad=10); ax[1].legend(fontsize=9); ax[1].grid(alpha=0.25)
fig.tight_layout(w_pad=3); fig.savefig("fig1_kmeans_nmi.png", dpi=900); plt.close(fig)

# Fig 2: rating eta^2
fig, ax = plt.subplots(figsize=(9, 4.6)); xs = list(range(3, 11))
for k in ["old","new","kmeans","balanced","ward"]:
    line(ax, rating, k, xs, ls="-" if k in ("old","new") else "--")
allv = [rating[k][x] for k in rating for x in xs if x in rating[k]]
pad(ax, xs, allv); lab(ax, xs, K_FULL); ax.set_yscale("log"); ax.set_ylim(min(allv)*0.75, max(allv)*1.35)
ax.set_ylabel("Rating η² (log scale, higher = better)", labelpad=8); ax.set_xlabel("Tree level (number of groups)", labelpad=8)
ax.set_title("Review score (rating) explained by the groups, all 5,286 papers", fontweight="bold", pad=10)
ax.legend(fontsize=9, ncol=2); ax.grid(alpha=0.25, which="both")
fig.tight_layout(); fig.savefig("fig2_rating.png", dpi=900); plt.close(fig)

# Fig 3: intrusion
fig, ax = plt.subplots(figsize=(10, 4.6))
groups = [("papers_only", ["old","new","kmeans","balanced","ward"]), ("with_description", ["old","new"])]
x0 = 0; ticks = []; tl = []
for g, ks in groups:
    for i, k in enumerate(ks):
        v = intr_full[g][k]; b = ax.bar(x0 + i, v, width=0.75, color=C[k], edgecolor="black", linewidth=1.4, label=N[k] if g == "papers_only" else None)
        ax.text(x0 + i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ticks.append(x0 + (len(ks) - 1) / 2); tl.append("Only the 5 papers shown" if g == "papers_only" else "Papers + node summary shown\n(trees only)")
    x0 += len(ks) + 1.2
ax.axhline(0.2, color="black", ls=":", lw=1.4); ax.text(5.15, 0.215, "chance = 0.20", ha="center", fontsize=8.5)
ax.set_xticks(ticks); ax.set_xticklabels(tl, fontsize=10.5); ax.set_ylim(0, 0.92); ax.set_xlim(-0.8, x0 - 0.9)
ax.set_ylabel("Intruder found (accuracy)", labelpad=8)
ax.set_title("Paper-intrusion test on the full trees (Qwen2.5-7B, levels 3-7)", fontweight="bold", pad=10)
ax.legend(fontsize=9, loc="upper left", ncol=3); ax.grid(alpha=0.25, axis="y")
fig.tight_layout(); fig.savefig("fig3_intrusion.png", dpi=900); plt.close(fig)
print("figs ok")
