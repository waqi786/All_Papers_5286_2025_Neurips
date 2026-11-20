"""CPU-only summary of analysis/results.json (written by analyze.py). No GPU, no models.

Writes into analysis/:
  summary.md                 all tables (5 review scores, mean over seeds, per-seed, wins, significance, text quality, NMI)
  summary_tables.json        the same numbers in machine-readable form
  fig_mean_eta2.png          mean over 3 seeds: eta^2 and eta^2-minus-random for 5 scores
  fig_alpha_sweep_s1.png     seed 1 alpha sweep (excess eta^2, mean of 5 scores) + text quality
Usage: python summarize.py [analysis_dir]
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis")
R = json.load(open(os.path.join(D, "results.json")))
F = ["rating", "quality", "clarity", "significance", "originality"]
SEEDS = sorted(R["baselines"])                       # s1, s2, s3
TREE = {"a1": "tree a=1 (old)", "a0.5": "tree a=0.5 (Sir)", "aadaptive": "tree adaptive a"}
BASE = {"kmeans": "k-means", "ward": "Ward", "balanced_kmeans": "balanced k-means"}
METHODS = list(TREE) + list(BASE)
NAME = {**TREE, **BASE}
LEVELS = sorted({l["level"] for r in R["runs"].values() for l in r["levels"]})
KOF = {l["level"]: l["K"] for l in R["runs"]["s1_a1"]["levels"]}


def get(seed, m, level, f, key):
    if m in TREE:
        r = R["runs"].get(f"{seed}_{m}")
        if r is None: return None
        row = next(x for x in r["levels"] if x["level"] == level)
    else:
        row = next(x for x in R["baselines"][seed] if x["level"] == level and x["method"] == m)
    return row[f][key] if f in F else row.get(f)


def ms(vals):
    v = [x for x in vals if x is not None]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))


OUT = {}
L = ["# Leaf-aware similarity on 256-paper NeurIPS 2025 subsets: full summary", "",
     f"Source: analysis/results.json (12 tree runs, 3 random subsets of 256 papers: seeds {', '.join(s[1:] for s in SEEDS)}).",
     "eta^2 = share of review-score variance explained by the clusters of a level. random = mean eta^2 of 1,000 random",
     "partitions with the same cluster sizes. excess = eta^2 - random (the fair number when cluster sizes differ).",
     "z, p = permutation test against those 1,000 random partitions. All tree levels have equal-size clusters",
     "(256/K papers each); balanced k-means is forced to the same sizes; k-means and Ward have free sizes.",
     "Levels 0-1 are shared by every run of a seed, so L1 is identical across alpha by design.", ""]

# ---------------------------------------------------------------- 1. mean over seeds, every score
L.append("## 1. Mean over the 3 seeds (eta^2 / excess), all five review scores\n")
OUT["mean"] = {}
for f in F:
    L.append(f"### {f}\n")
    L.append("| Level (K) | " + " | ".join(NAME[m] for m in METHODS) + " |")
    L.append("|---" * (len(METHODS) + 1) + "|")
    OUT["mean"][f] = {}
    for k in LEVELS:
        cells = []
        for m in METHODS:
            e = ms([get(s, m, k, f, "eta2") for s in SEEDS]); x = ms([get(s, m, k, f, "excess") for s in SEEDS])
            OUT["mean"][f].setdefault(m, {})[k] = dict(eta2_mean=e[0], eta2_sd=e[1], excess_mean=x[0], excess_sd=x[1], n=e[2])
            cells.append(f"{e[0]:.4f} / {x[0]:+.4f}")
        L.append(f"| L{k} ({KOF[k]}) | " + " | ".join(cells) + " |")
    L.append("")

# ---------------------------------------------------------------- 2. rating, mean +- sd
L.append("## 2. Rating: mean +- SD over seeds (eta^2)\n")
L.append("| Level (K) | " + " | ".join(NAME[m] for m in METHODS) + " |")
L.append("|---" * (len(METHODS) + 1) + "|")
for k in LEVELS:
    c = []
    for m in METHODS:
        d = OUT["mean"]["rating"][m][k]; c.append(f"{d['eta2_mean']:.4f} +- {d['eta2_sd']:.4f}")
    L.append(f"| L{k} ({KOF[k]}) | " + " | ".join(c) + " |")
L.append("")

# ---------------------------------------------------------------- 3. head-to-head wins (levels 2-7, where the trees differ)
L.append("## 3. Head-to-head: how often method A has higher eta^2 than method B\n")
L.append("Counted over 3 seeds x levels 2-7 = 18 cases per score (L1 excluded: identical by design).\n")
pairs = [("a0.5", "a1"), ("aadaptive", "a1"), ("aadaptive", "a0.5"),
         ("a1", "kmeans"), ("a0.5", "kmeans"), ("aadaptive", "kmeans"),
         ("a1", "ward"), ("a0.5", "ward"), ("aadaptive", "ward"),
         ("a1", "balanced_kmeans"), ("a0.5", "balanced_kmeans"), ("aadaptive", "balanced_kmeans")]
L.append("| A vs B | " + " | ".join(F) + " | all 5 scores |")
L.append("|---" * (len(F) + 2) + "|")
OUT["wins"] = {}
for a, b in pairs:
    row, tw, tn = [], 0, 0
    for f in F:
        w = n = 0
        for s in SEEDS:
            for k in LEVELS[1:]:
                va, vb = get(s, a, k, f, "eta2"), get(s, b, k, f, "eta2")
                n += 1; w += va > vb
        row.append(f"{w}/{n}"); tw += w; tn += n
        OUT["wins"].setdefault(f"{a}>{b}", {})[f] = [w, n]
    L.append(f"| {NAME[a]} > {NAME[b]} | " + " | ".join(row) + f" | {tw}/{tn} |")
L.append("")

# per-level wins for rating, Sir's alpha vs old
L.append("Rating only, per level (seeds where A > B, out of 3):\n")
L.append("| A vs B | " + " | ".join(f"L{k}" for k in LEVELS[1:]) + " |")
L.append("|---" * (len(LEVELS)) + "|")
for a, b in pairs[:3]:
    L.append(f"| {NAME[a]} > {NAME[b]} | " + " | ".join(
        str(sum(get(s, a, k, 'rating', 'eta2') > get(s, b, k, 'rating', 'eta2') for s in SEEDS)) for k in LEVELS[1:]) + " |")
L.append("")

# ---------------------------------------------------------------- 4. significance
L.append("## 4. How many (seed, level) cases are significant at p < 0.05 (permutation test)\n")
L.append("Levels 1-7 x 3 seeds = 21 cases per score.\n")
L.append("| Method | " + " | ".join(F) + " |")
L.append("|---" * (len(F) + 1) + "|")
OUT["significant"] = {}
for m in METHODS:
    c = []
    for f in F:
        n = sum(get(s, m, k, f, "p") < 0.05 for s in SEEDS for k in LEVELS)
        c.append(f"{n}/21"); OUT["significant"].setdefault(m, {})[f] = n
    L.append(f"| {NAME[m]} | " + " | ".join(c) + " |")
L.append("")

# ---------------------------------------------------------------- 5. per-seed, all scores, excess
L.append("## 5. Per seed, all scores: excess eta^2 (eta^2 - random), levels 2-7\n")
for s in SEEDS:
    runs = sorted(n.split("_", 1)[1] for n in R["runs"] if n.startswith(s + "_"))
    cols = runs + list(BASE)
    for f in F:
        L.append(f"**Seed {s[1:]}, {f}**\n")
        L.append("| Level | " + " | ".join(NAME.get(c, "tree a=" + c[1:]) for c in cols) + " |")
        L.append("|---" * (len(cols) + 1) + "|")
        for k in LEVELS[1:]:
            vals = []
            for c in cols:
                if c in BASE: vals.append(get(s, c, k, f, "excess"))
                else:
                    row = next(x for x in R["runs"][f"{s}_{c}"]["levels"] if x["level"] == k); vals.append(row[f]["excess"])
            L.append(f"| L{k} | " + " | ".join(f"{v:+.4f}" for v in vals) + " |")
        L.append("")

# ---------------------------------------------------------------- 6. alpha sweep (seed 1)
L.append("## 6. Alpha sweep on seed 1 (mean over levels 2-6)\n")
L.append("| alpha | " + " | ".join(f"{f} excess" for f in F) + " | mean of 5 | entail_2 | faithfulness | informativeness | NMI area | dendrogram purity |")
L.append("|---" * (len(F) + 7) + "|")
OUT["alpha_sweep_s1"] = {}
sweep = ["a1", "a0.75", "a0.5", "a0.25", "a0", "aadaptive"]
for a in sweep:
    r = R["runs"].get(f"s1_{a}")
    if r is None: continue
    lv = [x for x in r["levels"] if 2 <= x["level"] <= 6]
    ex = [float(np.mean([x[f]["excess"] for x in lv])) for f in F]
    allv = [x for x in r["levels"]]
    tq = {q: float(np.mean([x[q] for x in allv])) for q in ["entail_2", "faithfulness", "informativeness", "nmi_area"]}
    OUT["alpha_sweep_s1"][a] = dict(excess=dict(zip(F, ex)), mean_excess=float(np.mean(ex)), **tq, purity=r["dendrogram_purity"])
    L.append(f"| {a[1:]} | " + " | ".join(f"{v:+.4f}" for v in ex) + f" | {np.mean(ex):+.4f} | {tq['entail_2']:.4f} | {tq['faithfulness']:.4f} | {tq['informativeness']:.4f} | {tq['nmi_area']:.4f} | {r['dendrogram_purity']:.4f} |")
L.append("")

# ---------------------------------------------------------------- 7. text quality and topic agreement, mean over seeds
L.append("## 7. Text quality and topic agreement (mean over levels 1-7, then mean +- SD over 3 seeds)\n")
Q = ["words", "entail_2", "faithfulness", "informativeness", "spec_informativeness", "nmi_area"]
L.append("| Tree | " + " | ".join(Q) + " | dendrogram purity |")
L.append("|---" * (len(Q) + 2) + "|")
OUT["text_quality"] = {}
for m in TREE:
    c = []
    for q in Q:
        v = ms([float(np.mean([x[q] for x in R["runs"][f"{s}_{m}"]["levels"]])) for s in SEEDS])
        c.append(f"{v[0]:.4f} +- {v[1]:.4f}"); OUT["text_quality"].setdefault(m, {})[q] = v[:2]
    p = ms([R["runs"][f"{s}_{m}"]["dendrogram_purity"] for s in SEEDS])
    OUT["text_quality"][m]["purity"] = p[:2]
    L.append(f"| {NAME[m]} | " + " | ".join(c) + f" | {p[0]:.4f} +- {p[1]:.4f} |")
L.append("")

L.append("## 8. Topic agreement with OpenReview primary area (NMI), mean over seeds, per level\n")
L.append("| Level (K) | " + " | ".join(NAME[m] for m in METHODS) + " |")
L.append("|---" * (len(METHODS) + 1) + "|")
OUT["nmi"] = {}
for k in LEVELS:
    c = []
    for m in METHODS:
        v = ms([get(s, m, k, "nmi_area", None) for s in SEEDS])[0]; c.append(f"{v:.4f}"); OUT["nmi"].setdefault(m, {})[k] = v
    L.append(f"| L{k} ({KOF[k]}) | " + " | ".join(c) + " |")
L.append("")

from scipy.stats import wilcoxon
L.append("## 9. Paired test: new similarity vs old tree (a=1), same subsets, levels 2-7\n")
L.append("18 paired differences (3 seeds x 6 levels). Levels of one tree are nested, so the cases are not fully")
L.append("independent and these p-values are only a rough guide.\n")
L.append("| Comparison | measure | A better in | mean difference | Wilcoxon p |")
L.append("|---|---|---|---|---|")
OUT["paired"] = {}
for a in ["a0.5", "aadaptive"]:
    for lab, fn in [("rating eta^2", lambda A, B: A["rating"]["eta2"] - B["rating"]["eta2"]),
                    ("mean excess of 5 scores", lambda A, B: float(np.mean([A[f]["excess"] - B[f]["excess"] for f in F])))]:
        d = []
        for s in SEEDS:
            A = {x["level"]: x for x in R["runs"][f"{s}_{a}"]["levels"]}; B = {x["level"]: x for x in R["runs"][f"{s}_a1"]["levels"]}
            d += [fn(A[k], B[k]) for k in LEVELS[1:]]
        d = np.array(d); p = float(wilcoxon(d).pvalue)
        OUT["paired"][f"{a} vs a1 | {lab}"] = dict(pos=int((d > 0).sum()), n=len(d), mean=float(d.mean()), p=p)
        L.append(f"| {NAME[a]} vs {NAME['a1']} | {lab} | {(d > 0).sum()}/{len(d)} | {d.mean():+.4f} | {p:.4f} |")
L.append("")

open(os.path.join(D, "summary.md"), "w").write("\n".join(L) + "\n")
json.dump(OUT, open(os.path.join(D, "summary_tables.json"), "w"), indent=1)

# ---------------------------------------------------------------- figures
COL = {"a1": "#1f77b4", "a0.5": "#d62728", "aadaptive": "#2ca02c", "kmeans": "#7f7f7f", "ward": "#bcbd22", "balanced_kmeans": "#9467bd"}
STY = {"a1": "o-", "a0.5": "o-", "aadaptive": "o-", "kmeans": "s--", "ward": "^--", "balanced_kmeans": "d--"}
fig, ax = plt.subplots(2, 5, figsize=(22, 8), sharex=True)
for j, f in enumerate(F):
    for m in METHODS:
        e = [OUT["mean"][f][m][k]["eta2_mean"] for k in LEVELS]; x = [OUT["mean"][f][m][k]["excess_mean"] for k in LEVELS]
        ax[0, j].plot(LEVELS, e, STY[m], color=COL[m], label=NAME[m], lw=2 if m in TREE else 1.5, ms=5)
        ax[1, j].plot(LEVELS, x, STY[m], color=COL[m], label=NAME[m], lw=2 if m in TREE else 1.5, ms=5)
    ax[0, j].set_title(f"{f}: eta^2 (mean of 3 seeds)"); ax[1, j].set_title(f"{f}: eta^2 - random")
    ax[1, j].axhline(0, color="k", lw=0.8); ax[1, j].set_xlabel("tree level")
    for a in ax[:, j]: a.grid(alpha=0.3)
ax[0, 0].legend(fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(D, "fig_mean_eta2.png"), dpi=200); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for m in METHODS:
    e = [OUT["mean"]["rating"][m][k]["eta2_mean"] for k in LEVELS]; x = [OUT["mean"]["rating"][m][k]["excess_mean"] for k in LEVELS]
    ax[0].plot(LEVELS, e, STY[m], color=COL[m], label=NAME[m], lw=2 if m in TREE else 1.5, ms=5)
    ax[1].plot(LEVELS, x, STY[m], color=COL[m], label=NAME[m], lw=2 if m in TREE else 1.5, ms=5)
ax[0].set_title("Rating: eta^2 (mean of 3 seeds)"); ax[1].set_title("Rating: eta^2 - random (same sizes)")
ax[1].axhline(0, color="k", lw=0.8)
for a in ax: a.set_xlabel("tree level"); a.grid(alpha=0.3)
ax[0].legend(fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(D, "fig_rating_mean.png"), dpi=200); plt.close(fig)

if OUT["alpha_sweep_s1"]:
    num = [a for a in ["a1", "a0.75", "a0.5", "a0.25", "a0"] if a in OUT["alpha_sweep_s1"]]
    xs = [float(a[1:]) for a in num]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(xs, [OUT["alpha_sweep_s1"][a]["mean_excess"] for a in num], "o-", color="#d62728", label="fixed alpha")
    if "aadaptive" in OUT["alpha_sweep_s1"]:
        ax[0].axhline(OUT["alpha_sweep_s1"]["aadaptive"]["mean_excess"], color="#2ca02c", ls="--", label="adaptive alpha")
    ax[0].set_xlabel("alpha (weight on node-text similarity)"); ax[0].set_ylabel("excess eta^2, mean of 5 scores, L2-L6")
    ax[0].set_title("Seed 1 alpha sweep: review-score signal"); ax[0].legend(); ax[0].grid(alpha=0.3)
    for q, c in [("entail_2", "#1f77b4"), ("faithfulness", "#ff7f0e"), ("informativeness", "#9467bd"), ("nmi_area", "#7f7f7f")]:
        ax[1].plot(xs, [OUT["alpha_sweep_s1"][a][q] for a in num], "o-", color=c, label=q)
    ax[1].set_xlabel("alpha"); ax[1].set_title("Seed 1 alpha sweep: text quality and NMI"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(D, "fig_alpha_sweep_s1.png"), dpi=200); plt.close(fig)
print("SUMMARY_DONE ->", D)
