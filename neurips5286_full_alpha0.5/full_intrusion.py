"""Paper-intrusion test on the full 5,286-paper trees (old a = 1, new a = 0.5) and k-means / balanced k-means / Ward.
Same design as ../leafaware_256/intrusion.py: 4 papers of one cluster + 1 intruder from another cluster of the same
level; Qwen2.5-7B-Instruct (vLLM, greedy) must find the intruder. Levels 3-7, up to 30 clusters per level,
2 items per cluster. Conditions: papers_only (all methods) and with_description (trees). Chance = 0.2.
Writes analysis/full_intrusion.json and analysis/full_intrusion.md
"""
import json, os, re
from collections import defaultdict
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from tree_lib import Run, balanced_from

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, ".."); OUT = os.path.join(HERE, "analysis")
OLD = os.path.join(REPO, "results", "UF_random_prompts_all_base_blossom.json"); NEW = os.path.join(HERE, "runs", "full_a0.5", "results", "tree.json")
LEVELS = [3, 4, 5, 6, 7]; MAX_CL = 30; DRAWS = 2; CHARS = 450
trees = {"old_a1": Run(None, tree_path=OLD, name="old_a1", cfg={}), "new_a0.5": Run(None, tree_path=NEW, name="new_a0.5", cfg={})}
leaf = trees["old_a1"].leaf_ids
for t in trees.values(): t.pos = {p: i for i, p in enumerate(leaf)}
part = json.load(open(os.path.join(HERE, "paper_emb", "partitions.json")))["paper_ids"]; row = {p: i for i, p in enumerate(part)}
E = np.load(os.path.join(HERE, "paper_emb", "paper_embeddings.npy")).astype(np.float64)
X = E[[row[int(l)] if int(l) in row else row[l] for l in leaf]]
txt = {n["id"]: n["prompt"] for n in trees["old_a1"].levels[0]["nodes"]}; texts = [txt[l] for l in leaf]
def ptxt(t): t = " ".join(t.split()); return t[:CHARS] + ("..." if len(t) > CHARS else "")
def make_items(lab, seed):
    r = np.random.default_rng(seed); K = lab.max() + 1; items = []
    cl = [c for c in range(K) if (lab == c).sum() >= 4]
    for c in sorted(r.choice(cl, min(MAX_CL, len(cl)), replace=False)):
        inside = np.where(lab == c)[0]; outside = np.where(lab != c)[0]
        for d in range(DRAWS):
            four = r.choice(inside, 4, replace=False).tolist(); intr = int(r.choice(outside)); pos = int(r.integers(0, 5))
            items.append(dict(cluster=int(c), papers=four[:pos] + [intr] + four[pos:], answer=pos + 1))
    return items
def prompt(it, desc=None):
    head = "Below are five research papers. Four of them belong to the same research group and one does not."
    if desc: head += f"\nThe group is described as: \"{desc}\""
    body = "\n\n".join(f"Paper {i+1}: {ptxt(texts[p])}" for i, p in enumerate(it["papers"]))
    return [{"role": "user", "content": f"{head}\n\n{body}\n\nWhich paper does NOT belong to the group? Answer with the number only (1-5)."}]
jobs = []
for k in LEVELS:
    parts = {n: (t.labels(k), t.descriptions(k)) for n, t in trees.items()}
    K = int(parts["old_a1"][0].max() + 1); km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
    parts["kmeans"] = (km.labels_, None); parts["ward"] = (AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X), None)
    parts["balanced_kmeans"] = (balanced_from(X, km, np.bincount(parts["old_a1"][0])), None)
    for m, (lab, desc) in parts.items():
        for it in make_items(lab, 7000 + k):
            jobs.append(((m, k, "papers_only"), prompt(it), it["answer"]))
            if desc is not None: jobs.append(((m, k, "with_description"), prompt(it, desc[it["cluster"]]), it["answer"]))
    print("level", k, "K", K, flush=True)
print(len(jobs), "prompts", flush=True)
from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
outs = llm.chat([j[1] for j in jobs], SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=True)
acc = defaultdict(list); bad = 0
for (key, _, ans), o in zip(jobs, outs):
    m = re.search(r"[1-5]", o.outputs[0].text); bad += m is None; acc[key].append(int(m is not None and int(m.group()) == ans))
json.dump({"n_prompts": len(jobs), "unparsed": bad, "accuracy": {"|".join(map(str, k)): [float(np.mean(v)), len(v)] for k, v in acc.items()}},
          open(os.path.join(OUT, "full_intrusion.json"), "w"), indent=1)
NM = {"old_a1": "old tree", "new_a0.5": "new tree", "kmeans": "k-means", "balanced_kmeans": "balanced k-means", "ward": "Ward"}
L = ["# Paper-intrusion test on the full trees (Qwen2.5-7B-Instruct, greedy); chance = 0.20", "", f"{len(jobs)} prompts, {bad} unparsed (counted wrong).", ""]
for cond, ms in [("papers_only", list(NM)), ("with_description", ["old_a1", "new_a0.5"])]:
    L += [f"## {cond}\n", "| Level | " + " | ".join(NM[m] for m in ms) + " |", "|---" * (len(ms) + 1) + "|"]
    for k in LEVELS: L.append(f"| L{k} | " + " | ".join(f"{np.mean(acc[(m, k, cond)]):.3f}" for m in ms) + " |")
    L.append("| all | " + " | ".join(f"{np.mean([x for k in LEVELS for x in acc[(m, k, cond)]]):.3f}" for m in ms) + " |\n")
open(os.path.join(OUT, "full_intrusion.md"), "w").write("\n".join(L) + "\n")
print("FULL_INTRUSION_DONE ->", OUT)
