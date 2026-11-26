"""Prof. Chang's description metric for k-means, balanced k-means and Ward (and both trees), 256-paper subsets.
Runs inside leafaware_256/ as a Slurm GPU job (run_baseline_desc.sh).

Baselines have no text, so EVERY cluster of EVERY method gets a description written the same way:
Qwen2.5-7B-Instruct (greedy) reads the (up to) 20 member papers closest to the cluster centroid and writes a
2-3 sentence description of their common topic. The two trees (alpha=1 old, alpha=0.5 new) are described the
same way ("flat" descriptions), so the five methods are compared under identical conditions.
The trees' own hierarchical node summaries (from description_metrics.json) are shown as a reference.
Levels L2-L6 (K = 64, 32, 16, 8, 4), seeds 1-3, same K for every method (K = the tree's cluster count).
Writes analysis/baseline_desc_metric.{json,md}; descriptions cached in analysis/baseline_desc_cache.json.
"""
import json, os
import numpy as np, pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from tree_lib import Run, balanced_from
from desc_core import unit, cluster_prompt, generate, sir_scores

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, ".."); OUT = os.path.join(HERE, "analysis")
LEVELS = [2, 3, 4, 5, 6]; SEEDS = [1, 2, 3]
METHODS = [("a1", "tree a=1 (old)"), ("a0.5", "tree a=0.5 (new)"), ("kmeans", "k-means"),
           ("balanced_kmeans", "balanced k-means"), ("ward", "Ward")]

df = pd.read_csv(os.path.join(REPO, "data", "neurips_all.csv")); df = df[df["num_reviews"] >= 3].reset_index(drop=True)
np.random.seed(42); order = np.random.permutation(len(df))
PID = {new_id: str(df.iloc[i]["paper_id"]).strip() for new_id, i in enumerate(order)}
META = json.load(open(os.path.join(REPO, "data", "openreview_meta.json")))
AREAS = sorted({v.get("primary_area") for v in META.values() if v.get("primary_area")})
AREA_TEXT = [a.replace("_", " ") for a in AREAS]

# ---- 1. partitions + prompts
parts, jobs, DATA = {}, {}, {}
for seed in SEEDS:
    s = f"s{seed}"; sd = os.path.join(HERE, "subsets", s)
    X = np.load(os.path.join(sd, "paper_emb", "paper_embeddings.npy")).astype(np.float64)
    texts = [n["prompt"] for n in json.load(open(os.path.join(sd, "input.json")))["levels"][0]["nodes"]]
    orig = json.load(open(os.path.join(sd, "orig_ids.json")))
    A = np.array([AREAS.index((META.get(PID[o]) or {}).get("primary_area") or "other") for o in orig])
    assert len(X) == len(texts) == len(A)
    DATA[s] = A
    trees = {a: Run(os.path.join(HERE, "runs", f"{s}_{a}")) for a in ("a1", "a0.5")}
    for k in LEVELS:
        base = trees["a1"].labels(k); K = int(base.max() + 1)
        km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
        P = {"a1": base, "a0.5": trees["a0.5"].labels(k), "kmeans": km.labels_,
             "balanced_kmeans": balanced_from(X, km, np.bincount(base)),
             "ward": AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X)}
        for m, lab in P.items():
            lab = np.unique(lab, return_inverse=True)[1]; parts[(s, m, k)] = lab
            for c in range(lab.max() + 1):
                jobs[f"{s}|{m}|{k}|{c}"] = cluster_prompt(np.where(lab == c)[0], X, texts)
print(len(parts), "partitions", flush=True)

# ---- 2. descriptions (Qwen2.5-7B, cached / resumable)
desc = generate(jobs, os.path.join(OUT, "baseline_desc_cache.json"))

# ---- 3. embed + score
from sentence_transformers import SentenceTransformer
import torch
st = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda" if torch.cuda.is_available() else "cpu")
emb = lambda t: unit(st.encode(t, batch_size=128, convert_to_numpy=True, normalize_embeddings=True))
GN = emb(AREA_TEXT); rng = np.random.default_rng(0)
rows = []
for (s, m, k), lab in parts.items():
    D = emb([desc[f"{s}|{m}|{k}|{c}"] for c in range(lab.max() + 1)])
    rows.append(dict(seed=s, method=m, level=k, **sir_scores(lab, D, DATA[s], GN, len(AREAS), rng)))

# reference values from description_metrics.json (tree node summaries; central-paper rule for every method)
ref = json.load(open(os.path.join(OUT, "description_metrics.json")))
def tref(a, k, key): return float(np.mean([next(x for x in ref["runs"][f"s{sd}_{a}"]["levels"] if x["level"] == k)[key] for sd in SEEDS]))
def cref(m, k):
    if m in ("a1", "a0.5"): return tref(m, k, "central_sir_metric")
    return float(np.mean([next(x for x in ref["baselines"][f"s{sd}"] if x["level"] == k and x["method"] == m)["central_sir_metric"] for sd in SEEDS]))

# ---- 4. tables
def mean(m, k, key): return float(np.mean([r[key] for r in rows if r["method"] == m and r["level"] == k]))
def sd(m, k, key): return float(np.std([r[key] for r in rows if r["method"] == m and r["level"] == k]))
L = ["# Prof. Chang's metric for k-means, balanced k-means, Ward and both trees (256-paper subsets)", "",
     "Metric = mean over clusters c of sum_g p(g|c) cos(desc_c, name_g); g = the 13 OpenReview primary areas.",
     "Every cluster of every method is described the same way: Qwen2.5-7B-Instruct (greedy) reads the 20 member papers",
     "closest to the cluster centroid and writes a 2-3 sentence topic description. Embeddings: all-mpnet-base-v2.",
     "Same number of clusters K for every method. Mean over 3 seeds (sd in brackets). Best per row in bold.", ""]
def table(key, title, with_sd=True):
    L.append(f"## {title}\n"); L.append("| Level (K) | " + " | ".join(n for _, n in METHODS) + " |"); L.append("|---" * (len(METHODS) + 1) + "|")
    for k in LEVELS:
        v = [mean(m, k, key) for m, _ in METHODS]; best = int(np.argmax(v))
        cells = [(f"**{x:.4f}**" if i == best else f"{x:.4f}") + (f" ({sd(m, k, key):.4f})" if with_sd else "") for i, (x, (m, _)) in enumerate(zip(v, METHODS))]
        L.append(f"| L{k} ({2 ** (8 - k)}) | " + " | ".join(cells) + " |")
    L.append("")
table("sir_metric", "Prof. Chang's metric (higher is better)")
table("sir_random", "Same with descriptions shuffled among the clusters of the level (chance level)", False)
table("sir_excess", "Metric minus shuffled (how much better the description fits its own cluster than a random one)")
table("contrastive", "Contrastive: right areas minus all areas")
table("top1_area", "Top-1: closest area name = majority area of the cluster", False)
L.append("## Average over levels L2-L6 (Prof. Chang's metric)\n")
L.append("| " + " | ".join(n for _, n in METHODS) + " |"); L.append("|---" * len(METHODS) + "|")
L.append("| " + " | ".join(f"{np.mean([mean(m, k, 'sir_metric') for k in LEVELS]):.4f}" for m, _ in METHODS) + " |"); L.append("")
L.append("## Reference (not the same description method)\n")
L.append("Trees with their OWN hierarchical node summaries, and every method with the central-paper rule (description = the paper closest to the centroid).\n")
L.append("| Level (K) | old tree, own summaries | new tree, own summaries | " + " | ".join(f"{n}, central paper" for _, n in METHODS) + " |"); L.append("|---" * (len(METHODS) + 3) + "|")
for k in LEVELS:
    L.append(f"| L{k} ({2 ** (8 - k)}) | {tref('a1', k, 'sir_metric'):.4f} | {tref('a0.5', k, 'sir_metric'):.4f} | " + " | ".join(f"{cref(m, k):.4f}" for m, _ in METHODS) + " |")
L.append("")
ex = {m: {k: desc[f"s1|{m}|{k}|0"] for k in (4,)} for m, _ in METHODS}
L.append("## Example descriptions (seed 1, level 4, cluster 0 of each method)\n")
for m, n in METHODS: L.append(f"- **{n}:** {ex[m][4]}")
json.dump(dict(levels=LEVELS, seeds=SEEDS, areas=AREA_TEXT, rows=rows), open(os.path.join(OUT, "baseline_desc_metric.json"), "w"), indent=1)
open(os.path.join(OUT, "baseline_desc_metric.md"), "w").write("\n".join(L) + "\n")
print("BASELINE_DESC_DONE ->", OUT)
