"""Description-aware evaluation of the 256-paper trees (Prof. Chang's metric + extra checks).
Runs inside leafaware_256/ as a short Slurm job (run_desc_metrics.sh); needs the all-mpnet-base-v2 model
in ./hf_cache (only to embed node descriptions and the 13 primary-area names).

For every tree run and every level k = 1..7 (clusters c = the nodes of level k, description = node "prompt"):
 1. sir_metric   = mean_c sum_g p(g|c) * cos(desc_c, name_g)     (Prof. Chang)
                   p(g|c) = share of papers in c whose OpenReview primary area is g
 2. sir_random   = the same with descriptions shuffled among the clusters of that level (1,000 shuffles),
    sir_excess   = sir_metric - sir_random, sir_z, sir_p   (is the description better than a random one?)
 3. contrastive  = mean_c [ sum_g p(g|c) cos(c,g) - mean_g' cos(c,g') ]  (right areas vs. all areas)
 4. top1_area    = share of clusters whose closest area name (by description) is the cluster's majority area
 5. retrieval_r1 = share of clusters whose description is closest to its OWN paper centroid among all K
    retrieval_mrr  clusters of the level (no labels needed); chance = 1/K
Baselines (k-means, balanced k-means, Ward, same K) have no text, so for a reference every cluster - tree or
baseline - also gets a "central paper" description: the paper closest to the cluster centroid
(central_sir_metric, central_top1_area). This compares the groupings themselves under the same rule.
Whole-tree score:
 6. Dasgupta cost = sum_{i<j} w_ij |leaves(lca(i,j))|, w_ij = max(0, cos(paper_i, paper_j)); lower is better.
    Reported for every tree, a Ward tree and random balanced trees (mean of 20), and as a ratio to random.
Writes analysis/description_metrics.json and analysis/description_metrics.md
"""
import json, os, sys, glob
from collections import defaultdict, Counter
import numpy as np, pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import linkage

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, ".."); OUT = os.path.join(HERE, "analysis")
NPERM = 1000; rng = np.random.default_rng(0)

# ---- ids -> primary area (same mapping as analyze.py)
df = pd.read_csv(os.path.join(REPO, "data", "neurips_all.csv")); df = df[df["num_reviews"] >= 3].reset_index(drop=True)
np.random.seed(42); order = np.random.permutation(len(df))
PID = {new_id: str(df.iloc[i]["paper_id"]).strip() for new_id, i in enumerate(order)}
META = json.load(open(os.path.join(REPO, "data", "openreview_meta.json")))
AREAS = sorted({v.get("primary_area") for v in META.values() if v.get("primary_area")})
AREA_TEXT = [a.replace("_", " ") for a in AREAS]          # name of g, e.g. "machine learning for sciences"

from tree_lib import Run, balanced_from

def unit(M): M = np.asarray(M, dtype=np.float64); return M / np.linalg.norm(M, axis=1, keepdims=True)

def pgc(lab, A, K):  # K x G matrix of p(g|c)
    P = np.zeros((K, len(AREAS)))
    for c, a in zip(lab, A): P[c, a] += 1
    return P / P.sum(1, keepdims=True)

def desc_scores(lab, D, A, Xn):
    """lab: cluster per paper, D: K x 768 unit description embeddings, A: area index per paper, Xn: unit paper emb."""
    K = D.shape[0]; P = pgc(lab, A, K); S = D @ GN.T                       # K x G cosine(desc, area name)
    sir = float((P * S).sum(1).mean())
    null = np.array([(P * S[rng.permutation(K)]).sum(1).mean() for _ in range(NPERM)])
    contr = float(((P * S).sum(1) - S.mean(1)).mean())
    top1 = float(np.mean(S.argmax(1) == P.argmax(1)))
    C = unit(np.stack([Xn[lab == c].mean(0) for c in range(K)]))           # paper centroids
    R = D @ C.T; rank = (R > R[np.arange(K), np.arange(K)][:, None]).sum(1)  # 0 = own centroid is closest
    return dict(sir_metric=sir, sir_random=float(null.mean()), sir_excess=float(sir - null.mean()),
                sir_z=float((sir - null.mean()) / (null.std() + 1e-12)), sir_p=float((1 + (null >= sir).sum()) / (NPERM + 1)),
                contrastive=contr, top1_area=top1, retrieval_r1=float(np.mean(rank == 0)),
                retrieval_mrr=float(np.mean(1.0 / (rank + 1))), retrieval_chance=1.0 / K, K=K)

def central(lab, A, Xn):  # reference: description = the paper closest to the cluster centroid
    K = lab.max() + 1; P = pgc(lab, A, K); D = []
    for c in range(K):
        idx = np.where(lab == c)[0]; m = unit(Xn[idx].mean(0, keepdims=True))[0]; D.append(Xn[idx[np.argmax(Xn[idx] @ m)]])
    S = unit(np.stack(D)) @ GN.T
    return dict(central_sir_metric=float((P * S).sum(1).mean()), central_top1_area=float(np.mean(S.argmax(1) == P.argmax(1))))

def dasgupta_groups(groups_of_node, W):
    """groups_of_node: list of lists of child leaf-index arrays for every internal node."""
    cost = 0.0
    for ch in groups_of_node:
        n = sum(len(g) for g in ch); s = 0.0
        for a in range(len(ch)):
            for b in range(a + 1, len(ch)): s += W[np.ix_(ch[a], ch[b])].sum()
        cost += n * s
    return cost

def tree_groups(run):
    G = []
    for k in range(1, run.L + 1):
        for n in run.levels[k]["nodes"]:
            ch = run.kids.get(n["id"], [])
            if len(ch) >= 2: G.append([np.array([run.pos[l] for l in run.leaves(c)]) for c in ch])
    return G

def ward_groups(X):
    Z = linkage(X, method="ward"); N = len(X); members = {i: [i] for i in range(N)}; G = []
    for t, (a, b, _, _) in enumerate(Z):
        a, b = int(a), int(b); G.append([np.array(members[a]), np.array(members[b])]); members[N + t] = members.pop(a) + members.pop(b)
    return G

def random_groups(N, r):
    G = []; stack = [r.permutation(N)]
    while stack:
        idx = stack.pop()
        if len(idx) < 2: continue
        h = len(idx) // 2; G.append([idx[:h], idx[h:]]); stack += [idx[:h], idx[h:]]
    return G

# ---------------------------------------------------------------- embed
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda" if __import__("torch").cuda.is_available() else "cpu")
emb = lambda texts: unit(model.encode(texts, batch_size=128, convert_to_numpy=True, normalize_embeddings=True))
GN = emb(AREA_TEXT)

runs = [Run(d) for d in sorted(glob.glob(os.path.join(HERE, "runs", "*"))) if os.path.exists(os.path.join(d, "results", "tree.json"))]
RES = {"areas": AREA_TEXT, "runs": {}, "baselines": {}, "dasgupta": {}}
for seed in sorted({int(r.cfg["seed"]) for r in runs}):
    s = f"s{seed}"
    orig = json.load(open(os.path.join(HERE, "subsets", s, "orig_ids.json")))
    X = np.load(os.path.join(HERE, "subsets", s, "paper_emb", "paper_embeddings.npy")).astype(np.float64); Xn = unit(X)
    A = np.array([AREAS.index((META.get(PID[o]) or {}).get("primary_area") or "other") for o in orig])
    sr = [r for r in runs if int(r.cfg["seed"]) == seed]; base = next(r for r in sr if r.cfg["alpha"] in ("1", "1.0"))
    W = np.clip(Xn @ Xn.T, 0, None); np.fill_diagonal(W, 0)
    rnd = [dasgupta_groups(random_groups(len(X), np.random.default_rng(100 + i)), W) for i in range(20)]
    ward = dasgupta_groups(ward_groups(X), W)
    RES["dasgupta"][s] = {"random_mean": float(np.mean(rnd)), "random_sd": float(np.std(rnd)), "ward": ward}
    for r in sr:
        rows = []
        for k in range(1, r.L):
            lab = r.labels(k); D = emb(r.descriptions(k))
            rows.append(dict(level=k, **desc_scores(lab, D, A, Xn), **central(lab, A, Xn)))
        c = dasgupta_groups(tree_groups(r), W)
        RES["runs"][r.name] = dict(config=r.cfg, levels=rows)
        RES["dasgupta"][s][r.name] = c
        print(r.name, "done", flush=True)
    RES["baselines"][s] = []
    for k in range(1, base.L):
        K = int(base.labels(k).max() + 1); km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
        for m, lab in [("kmeans", km.labels_), ("ward", AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X)),
                       ("balanced_kmeans", balanced_from(X, km, np.bincount(base.labels(k))))]:
            RES["baselines"][s].append(dict(level=k, method=m, K=K, **central(lab, A, Xn)))

# ---------------------------------------------------------------- tables (mean over seeds)
SEEDS = sorted(RES["baselines"]); TR = [("a1", "tree a=1 (old)"), ("a0.5", "tree a=0.5 (new)"), ("aadaptive", "tree adaptive")]
LV = list(range(1, 8))
def tv(a, k, key): return [next(x for x in RES["runs"][f"{s}_{a}"]["levels"] if x["level"] == k)[key] for s in SEEDS if f"{s}_{a}" in RES["runs"]]
def bv(m, k, key): return [next(x for x in RES["baselines"][s] if x["level"] == k and x["method"] == m)[key] for s in SEEDS]
M = lambda v: float(np.mean(v))
L = ["# Description-aware metrics on the 256-paper trees", "",
     f"Areas (g): the {len(AREAS)} OpenReview primary areas; name of g = area id with '_' replaced by spaces.",
     "Description of a cluster = the node text ('prompt') at that level. Embeddings: all-mpnet-base-v2. Mean over 3 seeds.", ""]
for key, title in [("sir_metric", "Prof. Chang's metric: mean_c sum_g p(g|c) cos(desc_c, name_g)"),
                   ("sir_random", "Same metric with descriptions shuffled among clusters (chance level)"),
                   ("sir_excess", "Metric minus shuffled (how much the description beats a random one)"),
                   ("contrastive", "Contrastive: right areas minus all areas"),
                   ("top1_area", "Top-1: closest area name = majority area"),
                   ("retrieval_r1", "Description -> own paper cluster, Recall@1 (chance = 1/K)"),
                   ("retrieval_mrr", "Description -> own paper cluster, MRR")]:
    L.append(f"## {title}\n"); L.append("| Level (K) | " + " | ".join(n for _, n in TR) + (" | chance |" if key.startswith("retrieval_r1") else " |"))
    L.append("|---" * (len(TR) + 1 + (1 if key.startswith("retrieval_r1") else 0)) + "|")
    for k in LV:
        K = 2 ** (8 - k); cells = [f"{M(tv(a, k, key)):.4f}" for a, _ in TR]
        L.append(f"| L{k} ({K}) | " + " | ".join(cells) + (f" | {1/K:.4f} |" if key.startswith("retrieval_r1") else " |"))
    L.append("")
L.append("## Reference: description = central paper of each cluster (same rule for trees and baselines)\n")
for key in ["central_sir_metric", "central_top1_area"]:
    L.append(f"**{key}**\n"); L.append("| Level (K) | " + " | ".join(n for _, n in TR) + " | k-means | balanced k-means | Ward |"); L.append("|---" * 7 + "|")
    for k in LV:
        L.append(f"| L{k} ({2 ** (8 - k)}) | " + " | ".join(f"{M(tv(a, k, key)):.4f}" for a, _ in TR) + " | " + " | ".join(f"{M(bv(m, k, key)):.4f}" for m in ["kmeans", "balanced_kmeans", "ward"]) + " |")
    L.append("")
L.append("## Dasgupta cost of the whole tree (lower is better), per seed\n")
L.append("| Seed | " + " | ".join(n for _, n in TR) + " | Ward tree | random balanced (mean of 20) | old / random | new / random | Ward / random |"); L.append("|---" * 9 + "|")
for s in SEEDS:
    d = RES["dasgupta"][s]; rm = d["random_mean"]; v = [d.get(f"{s}_{a}") for a, _ in TR]
    L.append(f"| {s} | " + " | ".join(f"{x:.4g}" for x in v) + f" | {d['ward']:.4g} | {rm:.4g} | {v[0]/rm:.4f} | {v[1]/rm:.4f} | {d['ward']/rm:.4f} |")
L.append("")
json.dump(RES, open(os.path.join(OUT, "description_metrics.json"), "w"), indent=1)
open(os.path.join(OUT, "description_metrics.md"), "w").write("\n".join(L) + "\n")
print("DESCRIPTION_METRICS_DONE ->", OUT)
