"""Paper-intrusion test (after Chang et al., 2009, "Reading Tea Leaves") on the 256-paper trees.
Runs inside leafaware_256/ as a Slurm GPU job (run_intrusion.sh). Model: Qwen2.5-7B-Instruct from ./hf_cache (vLLM).

One item = 4 papers from one cluster + 1 "intruder" paper from another cluster of the same level, shuffled.
The LLM must say which paper does not belong. High accuracy = the cluster is coherent and clearly separated.
Conditions:
  papers_only       : only the 5 papers are shown (works for trees AND k-means / balanced k-means / Ward)
  with_description  : the tree node's description is shown too (trees only; tests whether the text helps)
Levels 2-6 (clusters of 4-64 papers), up to 30 clusters per level, 2 items per cluster, fixed random seeds,
the same items for every method where possible. Chance = 0.2.
Writes analysis/intrusion.json and analysis/intrusion.md
"""
import json, os, glob, re
from collections import defaultdict
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "analysis")
from tree_lib import Run, balanced_from

LEVELS = [2, 3, 4, 5, 6]; MAX_CL = 30; DRAWS = 2; CHARS = 450
def paper_text(t): t = " ".join(t.split()); return t[:CHARS] + ("..." if len(t) > CHARS else "")

def make_items(lab, texts, seed):
    r = np.random.default_rng(seed); K = lab.max() + 1; items = []
    cl = [c for c in range(K) if (lab == c).sum() >= 4]
    for c in sorted(r.choice(cl, min(MAX_CL, len(cl)), replace=False)):
        inside = np.where(lab == c)[0]; outside = np.where(lab != c)[0]
        for d in range(DRAWS):
            four = r.choice(inside, 4, replace=False).tolist(); intr = int(r.choice(outside))
            pos = int(r.integers(0, 5)); papers = four[:pos] + [intr] + four[pos:]
            items.append(dict(cluster=int(c), papers=papers, answer=pos + 1))
    return items

def prompt(item, texts, desc=None):
    head = "Below are five research papers. Four of them belong to the same research group and one does not."
    if desc: head += f"\nThe group is described as: \"{desc}\""
    body = "\n\n".join(f"Paper {i+1}: {paper_text(texts[p])}" for i, p in enumerate(item["papers"]))
    return [{"role": "user", "content": f"{head}\n\n{body}\n\nWhich paper does NOT belong to the group? Answer with the number only (1-5)."}]

runs = [Run(d) for d in sorted(glob.glob(os.path.join(HERE, "runs", "*"))) if os.path.exists(os.path.join(d, "results", "tree.json"))]
jobs = []  # (key, messages, answer)
for seed in sorted({int(r.cfg["seed"]) for r in runs}):
    s = f"s{seed}"
    X = np.load(os.path.join(HERE, "subsets", s, "paper_emb", "paper_embeddings.npy")).astype(np.float64)
    texts = [n["prompt"] for n in json.load(open(os.path.join(HERE, "subsets", s, "input.json")))["levels"][0]["nodes"]]
    sr = [r for r in runs if int(r.cfg["seed"]) == seed]; base = next(r for r in sr if r.cfg["alpha"] in ("1", "1.0"))
    for k in LEVELS:
        parts = {}
        for r in sr:
            parts[r.name.split("_", 1)[1]] = (r.labels(k), r.descriptions(k))
        K = int(base.labels(k).max() + 1); km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
        parts["kmeans"] = (km.labels_, None)
        parts["ward"] = (AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X), None)
        parts["balanced_kmeans"] = (balanced_from(X, km, np.bincount(base.labels(k))), None)
        for m, (lab, desc) in parts.items():
            for it in make_items(lab, texts, seed * 1000 + k):
                jobs.append(((s, m, k, "papers_only"), prompt(it, texts), it["answer"]))
                if desc is not None:
                    jobs.append(((s, m, k, "with_description"), prompt(it, texts, desc[it["cluster"]]), it["answer"]))
print(len(jobs), "prompts", flush=True)

from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
outs = llm.chat([j[1] for j in jobs], SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=True)
acc = defaultdict(list); bad = 0
for (key, _, ans), o in zip(jobs, outs):
    m = re.search(r"[1-5]", o.outputs[0].text); bad += m is None
    acc[key].append(int(m is not None and int(m.group()) == ans))
RES = {"n_prompts": len(jobs), "unparsed": bad, "accuracy": {"|".join(map(str, k)): [float(np.mean(v)), len(v)] for k, v in acc.items()}}
json.dump(RES, open(os.path.join(OUT, "intrusion.json"), "w"), indent=1)

SEEDS = sorted({k[0] for k in acc}); METH = ["a1", "a0.5", "aadaptive", "kmeans", "balanced_kmeans", "ward"]
NM = {"a1": "tree a=1 (old)", "a0.5": "tree a=0.5 (new)", "aadaptive": "tree adaptive", "kmeans": "k-means", "balanced_kmeans": "balanced k-means", "ward": "Ward"}
L = ["# Paper-intrusion test (Qwen2.5-7B-Instruct, greedy), mean accuracy over 3 seeds; chance = 0.20", "",
     f"{len(jobs)} prompts, {bad} answers could not be parsed (counted as wrong).", ""]
for cond in ["papers_only", "with_description"]:
    ms = METH if cond == "papers_only" else METH[:3]
    L.append(f"## {cond}\n"); L.append("| Level (K) | " + " | ".join(NM[m] for m in ms) + " |"); L.append("|---" * (len(ms) + 1) + "|")
    for k in LEVELS:
        L.append(f"| L{k} ({2 ** (8 - k)}) | " + " | ".join(f"{np.mean([np.mean(acc[(s, m, k, cond)]) for s in SEEDS if acc.get((s, m, k, cond))]):.3f}" for m in ms) + " |")
    allv = {m: np.mean([x for s in SEEDS for k in LEVELS for x in acc.get((s, m, k, cond), [])]) for m in ms}
    L.append("| all levels | " + " | ".join(f"{allv[m]:.3f}" for m in ms) + " |\n")
open(os.path.join(OUT, "intrusion.md"), "w").write("\n".join(L) + "\n")
print("INTRUSION_DONE ->", OUT)
