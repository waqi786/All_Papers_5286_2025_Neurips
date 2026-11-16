"""
Review-score comparison: Blossom tree vs. k-means vs. Ward vs. balanced k-means,
at tree levels 3-10, plus an analysis of how the score depends on cluster size.

    python compare.py <repo_root> [--perm 1000]

Reads (read-only):  results/UF_random_prompts_all_base_blossom.json
                    data/neurips_all.csv
                    results/experiments/baselines/paper_embeddings.npy
Writes only into the folder this script is in: results/, figures/.
"""
import json, os, sys, time, statistics as st
from collections import defaultdict
import numpy as np

ROOT = os.path.abspath(sys.argv[1]); HERE = os.path.dirname(os.path.abspath(__file__))
NPERM = int(sys.argv[sys.argv.index("--perm") + 1]) if "--perm" in sys.argv else 1000
OUT = os.path.join(HERE, "results"); FIG = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
FIELDS = ["rating", "quality", "clarity", "significance", "originality"]
LEVELS = [3, 4, 5, 6, 7, 8, 9, 10]
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

# ---------------------------------------------------------------- tree (same logic as scripts/experiments_report.py)
d = json.load(open(os.path.join(ROOT, "results", "UF_random_prompts_all_base_blossom.json")))
levels = d["levels"]; L = len(levels) - 1
level_of = {n["id"]: k for k, l in enumerate(levels) for n in l["nodes"]}
kids = defaultdict(list)
for k in range(L):
    nxt = {n["id"] for n in levels[k + 1]["nodes"]}; listed = defaultdict(list)
    for n in levels[k + 1]["nodes"]:
        for c in n.get("children") or []: listed[c].append(n["id"])
    for n in levels[k]["nodes"]:
        par = [p for p in (n.get("parent") or []) if p in nxt] or listed.get(n["id"], [])
        if par: kids[par[0]].append(n["id"])
def leaves_under(i):
    out, stack = [], [i]
    while stack:
        j = stack.pop(); ch = kids.get(j, []) if level_of[j] > 0 else []
        if ch: stack.extend(ch)
        else: out.append(j)
    return out
paper_ids = [n["id"] for n in levels[0]["nodes"]]
N = len(paper_ids); pos = {p: i for i, p in enumerate(paper_ids)}
def tree_labels(k):
    lab = np.full(N, -1)
    for c, n in enumerate(levels[k]["nodes"]):
        for leaf in leaves_under(n["id"]): lab[pos[leaf]] = c
    assert (lab >= 0).all(); return lab

# ---------------------------------------------------------------- scores (same logic as scripts/experiments_report.py)
import pandas as pd
df = pd.read_csv(os.path.join(ROOT, "data", "neurips_all.csv"))
df = df[df["num_reviews"] >= 3].reset_index(drop=True)
np.random.seed(42); order = np.random.permutation(len(df))
S = {f: np.full(N, np.nan) for f in FIELDS}
for new_id, i in enumerate(order):
    row = df.iloc[i]
    if new_id not in pos: continue
    for f in FIELDS:
        v = [float(row[f"{f}_{j}"]) for j in range(1, 6) if f"{f}_{j}" in df.columns and not pd.isna(row[f"{f}_{j}"])]
        if v: S[f][pos[new_id]] = st.mean(v)
log("papers", N, "rating mean", np.nanmean(S["rating"]).round(4))

# ---------------------------------------------------------------- embeddings
ep = os.path.join(ROOT, "results", "experiments", "baselines", "paper_embeddings.npy")
X = np.load(ep).astype(np.float64); assert X.shape[0] == N, X.shape
log("embeddings", X.shape)

# ---------------------------------------------------------------- methods
from sklearn.cluster import KMeans, AgglomerativeClustering
def kmeans(K): return KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
def balanced_from(km, sizes, iters=10):
    """k-means whose cluster sizes are forced to equal the tree's sizes at this level.
    Capacity-constrained assignment (greedy on sorted distances), then centroid update; repeated."""
    C = km.cluster_centers_.copy(); K = len(C); cap0 = np.array(sorted(sizes, reverse=True))
    lab = None
    for it in range(iters):
        D = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
        # give the largest capacities to the clusters that want the most papers
        want = np.bincount(D.argmin(1), minlength=K); cap = np.empty(K, int); cap[np.argsort(-want)] = cap0
        idx = np.argsort(D, axis=None); left = cap.copy(); new = np.full(N, -1); done = 0
        for flat in idx:
            i, c = divmod(flat, K)
            if new[i] < 0 and left[c] > 0:
                new[i] = c; left[c] -= 1; done += 1
                if done == N: break
        if lab is not None and (new == lab).all(): break
        lab = new
        for c in range(K): C[c] = X[lab == c].mean(0)
    return lab

def eta2(lab, y):
    m = ~np.isnan(y); lab, y = lab[m], y[m]
    u, inv = np.unique(lab, return_inverse=True); cnt = np.bincount(inv); mu = y.mean()
    ssb = (np.bincount(inv, weights=y) ** 2 / cnt).sum() - len(y) * mu * mu; sst = ((y - mu) ** 2).sum()
    k = len(u); n = len(y); msw = (sst - ssb) / (n - k)
    return ssb / sst, (ssb - (k - 1) * msw) / (sst + msw)        # eta^2, omega^2 (size/K-adjusted)
rng = np.random.default_rng(42)
def test(lab, y):
    e, w = eta2(lab, y); m = ~np.isnan(y); yy = y[m]; ll = lab[m]
    null = np.array([eta2(ll, rng.permutation(yy))[0] for _ in range(NPERM)])
    return dict(eta2=e, omega2=w, random=null.mean(), z=(e - null.mean()) / null.std(),
                p=(1 + (null >= e).sum()) / (NPERM + 1), excess=e - null.mean())

# ---------------------------------------------------------------- main comparison
rows, parts = [], {}
for k in LEVELS:
    tl = tree_labels(k); K = len(levels[k]["nodes"]); sizes = np.bincount(tl)
    log(f"level {k}: K={K}")
    km = kmeans(K)
    P = {"tree": tl, "kmeans": km.labels_, "ward": AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X),
         "balanced_kmeans": balanced_from(km, sizes)}
    parts[k] = {m: v.tolist() for m, v in P.items()}
    for m, lab in P.items():
        sz = np.bincount(lab)
        r = dict(level=k, K=K, method=m, size_min=int(sz.min()), size_median=float(np.median(sz)), size_max=int(sz.max()),
                 n_small_lt8=int((sz < 8).sum()), share_papers_in_small=float(sz[sz < 8].sum() / N))
        for f in FIELDS: r[f] = test(lab, S[f])
        rows.append(r)
        log(f"   {m:16s} eta2={r['rating']['eta2']:.4f} rand={r['rating']['random']:.4f} z={r['rating']['z']:.1f} "
            f"omega2={r['rating']['omega2']:.4f} sizes {r['size_min']}-{r['size_max']}")
json.dump(rows, open(os.path.join(OUT, "comparison.json"), "w"), indent=1)
json.dump(parts, open(os.path.join(OUT, "partitions_L3_L10.json"), "w"))

# ---------------------------------------------------------------- score vs cluster size
y = S["rating"]; mu = np.nanmean(y); sd = np.nanstd(y)
size_rows = []
for k in LEVELS:
    for m in ["tree", "kmeans", "ward", "balanced_kmeans"]:
        lab = np.array(parts[k][m]); mm = ~np.isnan(y)
        for c in np.unique(lab):
            v = y[(lab == c) & mm]
            size_rows.append(dict(level=k, method=m, cluster=int(c), size=int(len(v)), mean=float(v.mean()),
                                  contrib=float(len(v) * (v.mean() - mu) ** 2)))
json.dump(size_rows, open(os.path.join(OUT, "clusters.json"), "w"))
log("done; files in", OUT)

# ---------------------------------------------------------------- figures
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
COL = {"tree": "#2f4fb5", "kmeans": "#d9480f", "ward": "#2b8a3e", "balanced_kmeans": "#9c36b5"}
NAME = {"tree": "Blossom tree (ours)", "kmeans": "k-means", "ward": "Ward", "balanced_kmeans": "balanced k-means (tree sizes)"}
R = pd.DataFrame([dict(level=r["level"], K=r["K"], method=r["method"], **{a: r["rating"][a] for a in ["eta2", "omega2", "random", "z"]}) for r in rows])
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for m in COL:
    q = R[R.method == m].sort_values("K"); ms = N / q.K
    ax[0].plot(ms, q.eta2, "o-", color=COL[m], label=NAME[m])
    ax[1].plot(ms, q.eta2 - q.random, "o-", color=COL[m], label=NAME[m])
    ax[2].plot(ms, q.z, "o-", color=COL[m], label=NAME[m])
q = R[R.method == "tree"].sort_values("K"); ax[0].plot(N / q.K, q.random, "k--", lw=1, label="random (same sizes)")
for a, t in zip(ax, ["η² (rating)", "η² minus random η² (same sizes)", "z-score vs random"]):
    a.set_xscale("log", base=2); a.set_xlabel("mean cluster size (papers)"); a.set_title(t); a.grid(alpha=0.3)
ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_score_vs_cluster_size.png"), dpi=200)
C = pd.DataFrame(size_rows)
for k in [3, 4, 5]:
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for a, m in zip(ax, COL):
        q = C[(C.level == k) & (C.method == m)]
        a.scatter(q["size"], q["mean"], s=9, alpha=0.6, color=COL[m])
        ns = np.logspace(0, np.log10(max(C[C.level == k]["size"].max(), 2)), 100)
        a.plot(ns, mu + 1.96 * sd / np.sqrt(ns), "k--", lw=0.8); a.plot(ns, mu - 1.96 * sd / np.sqrt(ns), "k--", lw=0.8)
        a.axhline(mu, color="grey", lw=0.6); a.set_xscale("log"); a.set_title(f"{NAME[m]} (L{k}, K={len(q)})", fontsize=10)
        a.set_xlabel("cluster size (papers)"); a.grid(alpha=0.3)
    ax[0].set_ylabel("mean rating of cluster")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"fig2_cluster_mean_vs_size_L{k}.png"), dpi=200)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
bins = [0, 4, 8, 16, 32, 64, 128, 256, 100000]; lab_b = ["<4", "4-7", "8-15", "16-31", "32-63", "64-127", "128-255", "256+"]
for a, k in zip(ax, [3, 4, 5]):
    w = 0.2
    for j, m in enumerate(COL):
        q = C[(C.level == k) & (C.method == m)]; tot = q.contrib.sum()
        share = [q[(q["size"] >= lo) & (q["size"] < hi)].contrib.sum() / tot for lo, hi in zip(bins, bins[1:])]
        a.bar(np.arange(len(lab_b)) + (j - 1.5) * w, share, w, color=COL[m], label=NAME[m])
    a.set_xticks(range(len(lab_b)), lab_b, fontsize=8); a.set_xlabel("cluster size (papers)"); a.set_title(f"L{k}: share of between-cluster variance")
ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_variance_share_by_size.png"), dpi=200)
log("figures in", FIG)
