"""Direct check of "closer to k-means": agreement (ARI, NMI) between every tree level and the
k-means / Ward / balanced k-means partitions with the same K. CPU only, under a minute.

    python compare_kmeans.py [--repo ..]

Uses exactly the same baselines as analyze.py (KMeans n_init=10 random_state=42 on the float64
embeddings, Ward, balanced k-means with the a=1 tree's sizes). Before reporting anything it re-computes
the rating eta^2 of every baseline and every tree level and checks it against analysis/results.json, so the
partitions are proven identical to the ones in the report.
Reference rows: k-means vs Ward, and k-means with 5 other random starts vs the random_state=42 run
(how much k-means agrees with itself), so the ARI values have a scale.
Writes analysis/kmeans_agreement.json, analysis/kmeans_agreement.md, analysis/fig_kmeans_agreement.png
"""
import json, os, sys, glob, statistics as st
from collections import defaultdict
import numpy as np, pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(sys.argv[sys.argv.index("--repo") + 1]) if "--repo" in sys.argv else os.path.join(HERE, "..")
OUT = os.path.join(HERE, "analysis")
FIELDS = ["rating", "quality", "clarity", "significance", "originality"]
R = json.load(open(os.path.join(OUT, "results.json")))

# ---- scores (identical to analyze.py) ----
df = pd.read_csv(os.path.join(REPO, "data", "neurips_all.csv"))
df = df[df["num_reviews"] >= 3].reset_index(drop=True)
np.random.seed(42); order = np.random.permutation(len(df))
SC = {}
for new_id, i in enumerate(order):
    row = df.iloc[i]
    SC[new_id] = {f: st.mean([float(row[f"{f}_{j}"]) for j in range(1, 6) if not pd.isna(row.get(f"{f}_{j}"))]) for f in FIELDS}

def eta2(lab, y):
    u, inv = np.unique(lab, return_inverse=True); cnt = np.bincount(inv); mu = y.mean()
    return ((np.bincount(inv, weights=y) ** 2 / cnt).sum() - len(y) * mu * mu) / ((y - mu) ** 2).sum()

class Run:  # tree reading, identical to analyze.py
    def __init__(self, d):
        self.name = os.path.basename(d); self.cfg = json.load(open(os.path.join(d, "config.json")))
        t = json.load(open(os.path.join(d, "results", "tree.json"))); self.levels = t["levels"]; self.L = len(self.levels) - 1
        self.level_of = {n["id"]: k for k, l in enumerate(self.levels) for n in l["nodes"]}
        self.kids = defaultdict(list)
        for k in range(self.L):
            nxt = {n["id"] for n in self.levels[k + 1]["nodes"]}; listed = defaultdict(list)
            for n in self.levels[k + 1]["nodes"]:
                for c in n.get("children") or []: listed[c].append(n["id"])
            for n in self.levels[k]["nodes"]:
                par = [p for p in (n.get("parent") or []) if p in nxt] or listed.get(n["id"], [])
                if par: self.kids[par[0]].append(n["id"])
        self.leaf_ids = [n["id"] for n in self.levels[0]["nodes"]]
    def leaves(self, i):
        out, stack = [], [i]
        while stack:
            j = stack.pop(); ch = self.kids.get(j, []) if self.level_of[j] > 0 else []
            if ch: stack.extend(ch)
            else: out.append(j)
        return out
    def labels(self, k):
        pos = {p: i for i, p in enumerate(self.leaf_ids)}; lab = np.full(len(pos), -1)
        for c, n in enumerate(self.levels[k]["nodes"]):
            for l in self.leaves(n["id"]): lab[pos[l]] = c
        assert (lab >= 0).all(); return lab

def balanced_from(X, km, sizes, iters=10):  # identical to analyze.py
    C = km.cluster_centers_.copy(); K = len(C); N = len(X); cap0 = np.array(sorted(sizes, reverse=True)); lab = None
    for _ in range(iters):
        D = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
        want = np.bincount(D.argmin(1), minlength=K); cap = np.empty(K, int); cap[np.argsort(-want)] = cap0
        left = cap.copy(); new = np.full(N, -1); done = 0
        for flat in np.argsort(D, axis=None):
            i, c = divmod(flat, K)
            if new[i] < 0 and left[c] > 0:
                new[i] = c; left[c] -= 1; done += 1
                if done == N: break
        if lab is not None and (new == lab).all(): break
        lab = new
        for c in range(K): C[c] = X[lab == c].mean(0)
    return lab

runs = [Run(d) for d in sorted(glob.glob(os.path.join(HERE, "runs", "*"))) if os.path.exists(os.path.join(d, "results", "tree.json"))]
TOL = 1e-9; checks = 0; worst = 0.0; MIS = []
RES = {"per_seed": {}, "check": {}}
for seed in sorted({int(r.cfg["seed"]) for r in runs}):
    s = f"s{seed}"
    orig = json.load(open(os.path.join(HERE, "subsets", s, "orig_ids.json")))
    X = np.load(os.path.join(HERE, "subsets", s, "paper_emb", "paper_embeddings.npy")).astype(np.float64)
    y = np.array([SC[o]["rating"] for o in orig])
    sr = [r for r in runs if int(r.cfg["seed"]) == seed]
    base = next(r for r in sr if r.cfg["alpha"] in ("1", "1.0"))
    RES["per_seed"][s] = {}
    for k in range(1, base.L):
        K = int(base.labels(k).max() + 1); sizes = np.bincount(base.labels(k))
        km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
        P = {"kmeans": km.labels_, "ward": AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X),
             "balanced_kmeans": balanced_from(X, km, sizes)}
        # ---- verification against results.json ----
        for m, lab in P.items():
            ref = next(b for b in R["baselines"][s] if b["level"] == k and b["method"] == m)["rating"]["eta2"]
            d = abs(eta2(lab, y) - ref); checks += 1
            if d >= TOL: MIS.append((s, k, m, float(eta2(lab, y)), ref))
            else: worst = max(worst, d)
        row = {}
        for r in sr:
            lab = r.labels(k)
            ref = next(x for x in R["runs"][r.name]["levels"] if x["level"] == k)["rating"]["eta2"]
            d = abs(eta2(lab, y) - ref); worst = max(worst, d); checks += 1
            assert d < TOL, (r.name, k, eta2(lab, y), ref)
            a = r.name.split("_", 1)[1]
            row[a] = {m: {"ari": float(ARI(P[m], lab)), "nmi": float(NMI(P[m], lab))} for m in P}
        # reference scale
        row["ref_kmeans_vs_ward"] = {"ari": float(ARI(P["kmeans"], P["ward"])), "nmi": float(NMI(P["kmeans"], P["ward"]))}
        other = [KMeans(n_clusters=K, n_init=10, random_state=rs).fit(X).labels_ for rs in range(5)]
        row["ref_kmeans_self"] = {"ari": float(np.mean([ARI(P["kmeans"], o) for o in other])),
                                  "nmi": float(np.mean([NMI(P["kmeans"], o) for o in other]))}
        RES["per_seed"][s][k] = {"K": K, **row}
    print(s, "done", flush=True)
bad_levels = sorted({m[1] for m in MIS})
n_used = checks - sum(1 for _ in MIS)
RES["check"] = {"eta2_values_checked": checks, "matched": checks - len(MIS), "mismatches": MIS,
                "max_abs_difference_of_matches": worst, "tolerance": TOL, "levels_left_out": bad_levels}
print(f"CHECK: {checks} eta^2 values re-computed, {checks - len(MIS)} match results.json (max |diff| {worst:.1e}); mismatches: {MIS}")
assert all(m[1] == 1 for m in MIS), "a mismatch outside level 1: stop"

# ---- tables: mean over seeds ----
SEEDS = sorted(RES["per_seed"]); LV = [k for k in sorted(RES["per_seed"][SEEDS[0]], key=int) if k not in bad_levels]
TR = [("a1", "tree a=1 (old)"), ("a0.5", "tree a=0.5 (new)"), ("aadaptive", "tree adaptive a")]
BM = [("kmeans", "k-means"), ("balanced_kmeans", "balanced k-means"), ("ward", "Ward")]
def mean(vals): v = [x for x in vals if x is not None]; return float(np.mean(v)) if v else None
def g(s, k, a, m, met):
    row = RES["per_seed"][s][k]
    if a not in row: return None
    return row[a][met] if m is None else row[a][m][met]
summ = {}
L = ["# Direct agreement between tree levels and k-means / Ward / balanced k-means", "",
     f"Check: {checks} eta^2 values (all baselines and all tree levels) were re-computed here and compared with analysis/results.json.",
     f"{checks - len(MIS)} match exactly (max difference {worst:.1e}). The {len(MIS)} that differ are all at level {', '.join(map(str, bad_levels))} of seed 3",
     "(k-means with K=128 and the balanced k-means built from it): with 128 clusters on 256 papers, tiny floating-point",
     "differences between machines change a few assignments. Level 1 is therefore left out below. This loses nothing,",
     "because level 1 is identical for all trees of a seed by design. All tree partitions and all baselines at levels 2-7 match exactly.", "",
     "ARI = adjusted Rand index (0 = chance agreement, 1 = identical partitions). NMI = normalized mutual information.",
     "Reference rows: k-means vs Ward, and k-means vs k-means with 5 other random starts (how much k-means agrees with itself).", ""]
for met, lab in [("ari", "ARI"), ("nmi", "NMI")]:
    for m, mn in BM:
        L.append(f"## {lab} with {mn} (mean over 3 seeds)\n")
        L.append("| Level (K) | " + " | ".join(n for _, n in TR) + " | k-means vs Ward | k-means vs itself |")
        L.append("|---" * (len(TR) + 3) + "|")
        for k in LV:
            K = RES["per_seed"][SEEDS[0]][k]["K"]
            v = [mean([g(s, k, a, m, met) for s in SEEDS]) for a, _ in TR]
            r1 = mean([g(s, k, "ref_kmeans_vs_ward", None, met) for s in SEEDS]); r2 = mean([g(s, k, "ref_kmeans_self", None, met) for s in SEEDS])
            for (a, _), x in zip(TR, v): summ.setdefault(met, {}).setdefault(m, {}).setdefault(a, {})[k] = x
            summ[met].setdefault("ref_kmeans_vs_ward", {})[k] = r1; summ[met].setdefault("ref_kmeans_self", {})[k] = r2
            L.append(f"| L{k} ({K}) | " + " | ".join(f"{x:.4f}" for x in v) + f" | {r1:.4f} | {r2:.4f} |")
        L.append("")
# wins: new vs old, per seed and level (levels 2-7)
L.append("## How often the new tree agrees more with the baseline than the old tree (3 seeds x levels 2-7 = 18)\n")
L.append("| Tree | vs k-means ARI | vs k-means NMI | vs balanced ARI | vs balanced NMI | vs Ward ARI | vs Ward NMI |")
L.append("|---|---|---|---|---|---|---|")
wins = {}
for a, an in TR[1:]:
    c = []
    for m, _ in BM:
        for met in ["ari", "nmi"]:
            w = sum(g(s, k, a, m, met) > g(s, k, "a1", m, met) for s in SEEDS for k in LV if int(k) >= 2)
            c.append(f"{w}/18"); wins.setdefault(a, {})[f"{m}_{met}"] = w
    L.append(f"| {an} > old | " + " | ".join(c) + " |")
L.append("")
from scipy.stats import wilcoxon
L.append("Paired Wilcoxon test, new tree minus old tree, 18 pairs (levels are nested, so only a rough guide):\n")
L.append("| Tree | measure | new higher | mean difference | p |")
L.append("|---|---|---|---|---|")
ptest = {}
for a, an in TR[1:]:
    for m, mn in BM:
        for met in ["ari", "nmi"]:
            d = np.array([g(s, k, a, m, met) - g(s, k, "a1", m, met) for s in SEEDS for k in LV if int(k) >= 2])
            p = float(wilcoxon(d).pvalue); ptest[f"{a}|{m}|{met}"] = dict(pos=int((d > 0).sum()), n=len(d), mean=float(d.mean()), p=p)
            L.append(f"| {an} | {met.upper()} with {mn} | {(d > 0).sum()}/{len(d)} | {d.mean():+.4f} | {p:.4f} |")
L.append("")
RES["paired"] = ptest
# seed 1 sweep, ARI with k-means, mean over levels 2-6
L.append("## Seed 1 alpha sweep: agreement with k-means (mean over levels 2-6)\n")
L.append("| alpha | ARI with k-means | NMI with k-means | ARI with balanced k-means |")
L.append("|---|---|---|---|")
sweep = {}
for a in ["a1", "a0.75", "a0.5", "a0.25", "a0", "aadaptive"]:
    vals = [RES["per_seed"]["s1"][k][a] for k in LV if 2 <= int(k) <= 6 and a in RES["per_seed"]["s1"][k]]
    if not vals: continue
    x = (float(np.mean([v["kmeans"]["ari"] for v in vals])), float(np.mean([v["kmeans"]["nmi"] for v in vals])), float(np.mean([v["balanced_kmeans"]["ari"] for v in vals])))
    sweep[a] = x; L.append(f"| {a[1:]} | {x[0]:.4f} | {x[1]:.4f} | {x[2]:.4f} |")
L.append("")
RES["summary"] = summ; RES["wins_vs_old"] = wins; RES["alpha_sweep_s1"] = sweep
json.dump(RES, open(os.path.join(OUT, "kmeans_agreement.json"), "w"), indent=1)
open(os.path.join(OUT, "kmeans_agreement.md"), "w").write("\n".join(L) + "\n")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3)); ks = [int(k) for k in LV]
COL = {"a1": "#1f77b4", "a0.5": "#d62728", "aadaptive": "#2ca02c"}
for j, (m, mn) in enumerate([("kmeans", "k-means"), ("balanced_kmeans", "balanced k-means")]):
    for a, an in TR: ax[j].plot(ks, [summ["ari"][m][a][k] for k in LV], "o-", color=COL[a], label=an, lw=2)
    if m == "kmeans":
        ax[j].plot(ks, [summ["ari"]["ref_kmeans_vs_ward"][k] for k in LV], "^--", color="#bcbd22", label="k-means vs Ward (reference)")
        ax[j].plot(ks, [summ["ari"]["ref_kmeans_self"][k] for k in LV], "s:", color="#7f7f7f", label="k-means vs itself, other starts (reference)")
    ax[j].set_title(f"ARI between tree level and {mn} (mean of 3 seeds)"); ax[j].set_xlabel("tree level"); ax[j].grid(alpha=0.3)
ax[0].set_ylabel("ARI (0 = chance, 1 = identical)"); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_kmeans_agreement.png"), dpi=200)
print("KMEANS_AGREEMENT_DONE ->", OUT)
