"""Prof. Chang's description metric for k-means, balanced k-means and Ward (and both trees), full 5,286-paper corpus.
Runs inside neurips5286_full_alpha0.5/ as a Slurm GPU job (run_full_baseline_desc.sh).

Baselines have no text, so EVERY cluster of EVERY method gets a description written the same way:
Qwen2.5-7B-Instruct (greedy) reads the (up to) 20 member papers closest to the cluster centroid and writes a
2-3 sentence description of their common topic. The two trees (old a=1, new a=0.5) are described the same way
("flat" descriptions), so the five methods are compared under identical conditions. The trees' own hierarchical
node summaries (from full_metrics.json) are shown as a reference.
Levels L3-L10, same K for every method (K = the old tree's cluster count, as in full_metrics.py).
Writes analysis/full_baseline_desc_metric.{json,md}; descriptions cached in analysis/full_baseline_desc_cache.json.
"""
import json, os
import numpy as np, pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from tree_lib import Run, balanced_from
from desc_core import unit, cluster_prompt, generate, sir_scores

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, ".."); OUT = os.path.join(HERE, "analysis")
OLD = os.path.join(REPO, "results", "UF_random_prompts_all_base_blossom.json"); NEW = os.path.join(HERE, "runs", "full_a0.5", "results", "tree.json")
METHODS = [("old_a1", "tree a=1 (old)"), ("new_a0.5", "tree a=0.5 (new)"), ("kmeans", "k-means"),
           ("balanced_kmeans", "balanced k-means"), ("ward", "Ward")]

df = pd.read_csv(os.path.join(REPO, "data", "neurips_all.csv")); df = df[df["num_reviews"] >= 3].reset_index(drop=True)
np.random.seed(42); order = np.random.permutation(len(df))
PID = {new_id: str(df.iloc[i]["paper_id"]).strip() for new_id, i in enumerate(order)}
META = json.load(open(os.path.join(REPO, "data", "openreview_meta.json")))
AREAS = sorted({v.get("primary_area") for v in META.values() if v.get("primary_area")}); AREA_TEXT = [a.replace("_", " ") for a in AREAS]

trees = {"old_a1": Run(None, tree_path=OLD, name="old_a1", cfg={}), "new_a0.5": Run(None, tree_path=NEW, name="new_a0.5", cfg={})}
leaf = trees["old_a1"].leaf_ids; assert sorted(leaf, key=str) == sorted(trees["new_a0.5"].leaf_ids, key=str)
for t in trees.values(): t.pos = {p: i for i, p in enumerate(leaf)}                 # same paper order for both trees
part = json.load(open(os.path.join(HERE, "paper_emb", "partitions.json")))["paper_ids"]; row = {p: i for i, p in enumerate(part)}
E = np.load(os.path.join(HERE, "paper_emb", "paper_embeddings.npy")).astype(np.float64)
X = E[[row[int(l)] if int(l) in row else row[l] for l in leaf]]
txt = {n["id"]: n["prompt"] for n in trees["old_a1"].levels[0]["nodes"]}; texts = [txt[l] for l in leaf]
A = np.array([AREAS.index((META.get(PID[int(l)]) or {}).get("primary_area") or "other") for l in leaf])
LEVELS = [k for k in range(3, 11) if k < min(t.L for t in trees.values())]

# ---- 1. partitions + prompts
parts, jobs = {}, {}
for k in LEVELS:
    base = trees["old_a1"].labels(k); K = int(base.max() + 1)
    km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
    P = {"old_a1": base, "new_a0.5": trees["new_a0.5"].labels(k), "kmeans": km.labels_,
         "balanced_kmeans": balanced_from(X, km, np.bincount(base)),
         "ward": AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X)}
    for m, lab in P.items():
        lab = np.unique(lab, return_inverse=True)[1]; parts[(m, k)] = lab
        for c in range(lab.max() + 1):
            jobs[f"{m}|{k}|{c}"] = cluster_prompt(np.where(lab == c)[0], X, texts)
    print("level", k, "K", K, flush=True)

# ---- 2. descriptions (Qwen2.5-7B, cached / resumable)
desc = generate(jobs, os.path.join(OUT, "full_baseline_desc_cache.json"))

# ---- 3. embed + score
from sentence_transformers import SentenceTransformer
import torch
st = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda" if torch.cuda.is_available() else "cpu")
emb = lambda t: unit(st.encode(t, batch_size=256, convert_to_numpy=True, normalize_embeddings=True))
GN = emb(AREA_TEXT); rng = np.random.default_rng(0)
R = {}
for (m, k), lab in parts.items():
    D = emb([desc[f"{m}|{k}|{c}"] for c in range(lab.max() + 1)])
    R[(m, k)] = sir_scores(lab, D, A, GN, len(AREAS), rng)

ref = json.load(open(os.path.join(OUT, "full_metrics.json")))["levels"]
def rget(m, k, key): o = ref.get(str(k), {}).get(m); return o.get(key) if o else None

# ---- 4. tables
f4 = lambda x: "-" if x is None else f"{x:.4f}"
L = ["# Prof. Chang's metric for k-means, balanced k-means, Ward and both trees (full 5,286 papers)", "",
     "Metric = mean over clusters c of sum_g p(g|c) cos(desc_c, name_g); g = the 13 OpenReview primary areas.",
     "Every cluster of every method is described the same way: Qwen2.5-7B-Instruct (greedy) reads the 20 member papers",
     "closest to the cluster centroid and writes a 2-3 sentence topic description. Embeddings: all-mpnet-base-v2.",
     "Same number of clusters K for every method (K of the old tree). Best per row in bold.", ""]
def table(key, title):
    L.append(f"## {title}\n"); L.append("| Level (K) | " + " | ".join(n for _, n in METHODS) + " |"); L.append("|---" * (len(METHODS) + 1) + "|")
    for k in LEVELS:
        v = [R[(m, k)][key] for m, _ in METHODS]; best = int(np.argmax(v))
        L.append(f"| L{k} ({R[('old_a1', k)]['K']}) | " + " | ".join(f"**{x:.4f}**" if i == best else f"{x:.4f}" for i, x in enumerate(v)) + " |")
    L.append("")
table("sir_metric", "Prof. Chang's metric (higher is better)")
table("sir_random", "Same with descriptions shuffled among the clusters of the level (chance level)")
table("sir_excess", "Metric minus shuffled (how much better the description fits its own cluster than a random one)")
table("contrastive", "Contrastive: right areas minus all areas")
table("top1_area", "Top-1: closest area name = majority area of the cluster")
L.append(f"## Average over levels L{LEVELS[0]}-L{LEVELS[-1]} (Prof. Chang's metric)\n")
L.append("| " + " | ".join(n for _, n in METHODS) + " |"); L.append("|---" * len(METHODS) + "|")
L.append("| " + " | ".join(f"{np.mean([R[(m, k)]['sir_metric'] for k in LEVELS]):.4f}" for m, _ in METHODS) + " |"); L.append("")
L.append("## Reference (not the same description method)\n")
L.append("Trees with their OWN hierarchical node summaries, and every method with the central-paper rule (description = the paper closest to the centroid).\n")
L.append("| Level (K) | old tree, own summaries | new tree, own summaries | " + " | ".join(f"{n}, central paper" for _, n in METHODS) + " |"); L.append("|---" * (len(METHODS) + 3) + "|")
for k in LEVELS:
    L.append(f"| L{k} ({R[('old_a1', k)]['K']}) | {f4(rget('old_a1', k, 'sir_metric'))} | {f4(rget('new_a0.5', k, 'sir_metric'))} | " + " | ".join(f4(rget(m, k, "central_sir_metric")) for m, _ in METHODS) + " |")
L.append("")
k0 = LEVELS[min(3, len(LEVELS) - 1)]
L.append(f"## Example descriptions (level {k0}, cluster 0 of each method)\n")
for m, n in METHODS: L.append(f"- **{n}:** {desc[f'{m}|{k0}|0']}")
json.dump(dict(levels=LEVELS, areas=AREA_TEXT, rows=[dict(method=m, level=k, **v) for (m, k), v in R.items()]),
          open(os.path.join(OUT, "full_baseline_desc_metric.json"), "w"), indent=1)
open(os.path.join(OUT, "full_baseline_desc_metric.md"), "w").write("\n".join(L) + "\n")
print("FULL_BASELINE_DESC_DONE ->", OUT)
