"""Paper-intrusion test WITH text descriptions for every method (Prof. Chang's request), full 5,286-paper corpus.
Runs inside neurips5286_full_alpha0.5/ (called by run_intrusion_desc_all.sh, one Slurm GPU job).

One item = 4 papers from one cluster + 1 intruder paper from another cluster of the same level, shuffled.
Qwen2.5-7B-Instruct (greedy) must say which paper does not belong. Chance = 0.20. Same items in every condition.
Conditions:
  papers_only      : only the 5 papers (all 5 methods)
  llm_description  : + the cluster description written the same way for every method (Qwen2.5-7B from the
                     20 most central papers; cached in analysis/full_baseline_desc_cache.json, see full_baseline_desc_metric.py)
  own_summary      : + the tree's own hierarchical node summary (trees only, reference)
Methods: old tree (a=1), new tree (a=0.5), k-means, balanced k-means, Ward; levels L3-L10;
up to 30 clusters per level, 4 items per cluster.
Safety check: before using a cached description, the partition is rebuilt and Prof. Chang's metric is recomputed
with the cached descriptions; it must equal the stored value in full_baseline_desc_metric.json. If not, the descriptions
of that partition are regenerated (same prompt) and this is reported.
Writes analysis/full_intrusion_desc.{json,md} and analysis/full_intrusion_desc_partitions.npz
"""
import json, os, re
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # run the vLLM engine in this process (no spawn)
from collections import defaultdict
import numpy as np, pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from tree_lib import Run, balanced_from
from desc_core import unit, cluster_prompt, sir_scores

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, ".."); OUT = os.path.join(HERE, "analysis")
LEVELS = [3, 4, 5, 6, 7, 8, 9, 10]; SEEDS = [0]; MAX_CL = 30; DRAWS = 4; CHARS = 450; NBOOT = 2000
METHODS = [("old_a1", "Old tree (a=1)"), ("new_a0.5", "New tree (a=0.5)"), ("kmeans", "k-means"), ("balanced_kmeans", "Balanced k-means"), ("ward", "Ward")]
COND = [("papers_only", "Papers only"), ("llm_description", "With LLM description (same for all methods)"), ("own_summary", "With the tree's own summary (reference)")]

df = pd.read_csv(os.path.join(REPO, "data", "neurips_all.csv")); df = df[df["num_reviews"] >= 3].reset_index(drop=True)
np.random.seed(42); order = np.random.permutation(len(df))
PID = {new_id: str(df.iloc[i]["paper_id"]).strip() for new_id, i in enumerate(order)}
META = json.load(open(os.path.join(REPO, "data", "openreview_meta.json")))
AREAS = sorted({v.get("primary_area") for v in META.values() if v.get("primary_area")}); AREA_TEXT = [a.replace("_", " ") for a in AREAS]

def ptxt(t): t = " ".join(str(t).split()); return t[:CHARS] + ("..." if len(t) > CHARS else "")
def make_items(lab, seed):
    r = np.random.default_rng(seed); K = lab.max() + 1; items = []
    cl = [c for c in range(K) if (lab == c).sum() >= 4]
    for c in sorted(r.choice(cl, min(MAX_CL, len(cl)), replace=False)):
        inside = np.where(lab == c)[0]; outside = np.where(lab != c)[0]
        for d in range(DRAWS):
            four = r.choice(inside, 4, replace=False).tolist(); intr = int(r.choice(outside)); pos = int(r.integers(0, 5))
            items.append(dict(cluster=int(c), papers=four[:pos] + [intr] + four[pos:], answer=pos + 1))
    return items
def iprompt(it, texts, desc=None):
    head = "Below are five research papers. Four of them belong to the same research group and one does not."
    if desc: head += f"\nThe group is described as: \"{desc}\""
    body = "\n\n".join(f"Paper {i+1}: {ptxt(texts[p])}" for i, p in enumerate(it["papers"]))
    return [{"role": "user", "content": f"{head}\n\n{body}\n\nWhich paper does NOT belong to the group? Answer with the number only (1-5)."}]

# ---- 1. partitions (identical code to full_baseline_desc_metric.py)
OLD = os.path.join(REPO, "results", "UF_random_prompts_all_base_blossom.json"); NEW = os.path.join(HERE, "runs", "full_a0.5", "results", "tree.json")
trees = {"old_a1": Run(None, tree_path=OLD, name="old_a1", cfg={}), "new_a0.5": Run(None, tree_path=NEW, name="new_a0.5", cfg={})}
leaf = trees["old_a1"].leaf_ids
LEVELS = [k for k in LEVELS if k < min(t.L for t in trees.values())]
for t in trees.values(): t.pos = {p: i for i, p in enumerate(leaf)}
part = json.load(open(os.path.join(HERE, "paper_emb", "partitions.json")))["paper_ids"]; row = {p: i for i, p in enumerate(part)}
E = np.load(os.path.join(HERE, "paper_emb", "paper_embeddings.npy")).astype(np.float64)
X = E[[row[int(l)] if int(l) in row else row[l] for l in leaf]]
txt = {n["id"]: n["prompt"] for n in trees["old_a1"].levels[0]["nodes"]}; texts = [txt[l] for l in leaf]
s = "s0"; DATA = {s: np.array([AREAS.index((META.get(PID[int(l)]) or {}).get("primary_area") or "other") for l in leaf])}
TEXTS = {s: texts}; XS = {s: X}; parts, own = {}, {}
for k in LEVELS:
    base = trees["old_a1"].labels(k); K = int(base.max() + 1)
    km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
    P = {"old_a1": base, "new_a0.5": trees["new_a0.5"].labels(k), "kmeans": km.labels_,
         "balanced_kmeans": balanced_from(X, km, np.bincount(base)),
         "ward": AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X)}
    for m, raw in P.items():
        u, lab = np.unique(raw, return_inverse=True); parts[(s, m, k)] = lab
        if m in trees:
            d = trees[m].descriptions(k); own[(s, m, k)] = [d[int(x)] for x in u]
    print("level", k, "K", K, flush=True)
np.savez_compressed(os.path.join(OUT, "full_intrusion_desc_partitions.npz"), **{"|".join(map(str, key)): v for key, v in parts.items()})

# ---- 2. check that cached descriptions belong to these partitions
cache = json.load(open(os.path.join(OUT, "full_baseline_desc_cache.json")))
stored = {("s0", r["method"], r["level"]): r["sir_metric"] for r in json.load(open(os.path.join(OUT, "full_baseline_desc_metric.json")))["rows"]}
SKIP = os.environ.get("SKIP_CACHE_CHECK") == "1"  # the check already passed for every partition in job 22427886 (log: 75/75 and 40/40)
if SKIP:
    check, regen = {}, []; print("cache check skipped (already verified in job 22427886)", flush=True)
else:
    from sentence_transformers import SentenceTransformer
    import torch
    # on CPU on purpose: CUDA must not be initialised before vLLM, otherwise vLLM has to spawn a new process
    st = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
    emb = lambda t: unit(st.encode(t, batch_size=128, convert_to_numpy=True, normalize_embeddings=True))
    GN = emb(AREA_TEXT); rng = np.random.default_rng(0); check, regen = {}, []
    for key, lab in parts.items():
        s, m, k = key; ks = [f"{m}|{k}|{c}" for c in range(lab.max() + 1)]
        if not all(x in cache for x in ks): regen.append(key); continue
        v = sir_scores(lab, emb([cache[x] for x in ks]), DATA[s], GN, len(AREAS), rng)["sir_metric"]
        check["|".join(map(str, key))] = [v, stored.get(key)]
        if stored.get(key) is None or abs(v - stored[key]) > 5e-4: regen.append(key)
    print(f"cache check: {len(parts) - len(regen)}/{len(parts)} partitions match the stored metric; regenerate: {regen}", flush=True)
    del st, emb
    import gc; gc.collect()


# ---- 3. one vLLM instance: regenerate mismatching descriptions (if any), then all intrusion prompts
from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.70, seed=0)
desc = {}
if regen:
    jobs = {f"{m}|{k}|{c}": cluster_prompt(np.where(parts[(s, m, k)] == c)[0], XS[s], TEXTS[s]) for (s, m, k) in regen for c in range(parts[(s, m, k)].max() + 1)}
    outs = llm.chat(list(jobs.values()), SamplingParams(temperature=0.0, max_tokens=120), use_tqdm=False)
    for kk, o in zip(jobs, outs): desc[kk] = o.outputs[0].text.strip()
    json.dump(desc, open(os.path.join(OUT, "full_intrusion_desc_regenerated.json"), "w"), indent=1)
D = lambda s, m, k, c: desc.get(f"{m}|{k}|{c}", cache.get(f"{m}|{k}|{c}"))
jobs = []
for (s, m, k), lab in parts.items():
    for it in make_items(lab, 7000 + k):
        jobs.append(((s, m, k, "papers_only"), iprompt(it, TEXTS[s]), it["answer"]))
        jobs.append(((s, m, k, "llm_description"), iprompt(it, TEXTS[s], D(s, m, k, it["cluster"])), it["answer"]))
        if (s, m, k) in own: jobs.append(((s, m, k, "own_summary"), iprompt(it, TEXTS[s], own[(s, m, k)][it["cluster"]]), it["answer"]))
print(len(jobs), "intrusion prompts", flush=True)
outs = llm.chat([j[1] for j in jobs], SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)
acc = defaultdict(list); bad = 0
for (key, _, ans), o in zip(jobs, outs):
    mm = re.search(r"[1-5]", o.outputs[0].text); bad += mm is None; acc[key].append(int(mm is not None and int(mm.group()) == ans))

# ---- 4. tables (+ bootstrap 95% CI over items, all levels and seeds pooled)
def pooled(m, cond, k=None): return [x for s in [f"s{i}" for i in SEEDS] for kk in LEVELS if k in (None, kk) for x in acc.get((s, m, kk, cond), [])]
brng = np.random.default_rng(1)
def ci(v): v = np.array(v); b = brng.choice(v, (NBOOT, len(v))).mean(1); return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
SUM = {}
for cond, _ in COND:
    for m, _ in METHODS:
        v = pooled(m, cond)
        if v: SUM[f"{m}|{cond}"] = dict(acc=float(np.mean(v)), n=len(v), ci=ci(v), levels={k: float(np.mean(pooled(m, cond, k))) for k in LEVELS})
gain = {m: SUM[f"{m}|llm_description"]["acc"] - SUM[f"{m}|papers_only"]["acc"] for m, _ in METHODS}
json.dump(dict(n_prompts=len(jobs), unparsed=bad, regenerated=["|".join(map(str, r)) for r in regen], cache_check=check, summary=SUM, gain=gain,
               accuracy={"|".join(map(str, k)): [float(np.mean(v)), len(v)] for k, v in acc.items()}), open(os.path.join(OUT, "full_intrusion_desc.json"), "w"), indent=1)
L = ["# Paper-intrusion test with text descriptions for every method (full 5,286 papers)", "",
     "Qwen2.5-7B-Instruct (greedy) finds the intruder among 5 papers (4 from one cluster + 1 from another). Chance = 0.20.",
     "Same items in every condition. Levels L3-L10, up to 30 clusters per level, 4 items per cluster.",
     f"{len(jobs)} prompts, {bad} unparsed (counted wrong). Cached descriptions verified for {len(parts) - len(regen)}/{len(parts)} partitions" + (" (check run in job 22427886: the rebuilt partitions reproduce the stored metric exactly)" if SKIP else "")
     + (f"; regenerated: {', '.join('|'.join(map(str, r)) for r in regen)}." if regen else "."), ""]
L += ["## Accuracy over all levels (95% bootstrap CI)\n", "| Method | " + " | ".join(n for _, n in COND) + " | Gain from LLM description |", "|---" * (len(COND) + 2) + "|"]
for m, n in METHODS:
    cells = [(f"{SUM[f'{m}|{c}']['acc']:.3f} [{SUM[f'{m}|{c}']['ci'][0]:.3f}, {SUM[f'{m}|{c}']['ci'][1]:.3f}]" if f"{m}|{c}" in SUM else "-") for c, _ in COND]
    L.append(f"| {n} | " + " | ".join(cells) + f" | {gain[m]:+.3f} |")
L.append("")
for cond, cn in COND:
    ms = [(m, n) for m, n in METHODS if f"{m}|{cond}" in SUM]
    L += [f"## {cn}: accuracy per level\n", "| Level (K) | " + " | ".join(n for _, n in ms) + " |", "|---" * (len(ms) + 1) + "|"]
    for k in LEVELS:
        v = [SUM[f"{m}|{cond}"]["levels"][k] for m, _ in ms]; b = int(np.argmax(v))
        L.append(f"| L{k} ({parts[('s0', 'old_a1', k)].max() + 1}) | " + " | ".join(f"**{x:.3f}**" if i == b else f"{x:.3f}" for i, x in enumerate(v)) + " |")
    L.append("")
open(os.path.join(OUT, "full_intrusion_desc.md"), "w").write("\n".join(L) + "\n")
print("INTRUSION_DESC_FULL_DONE ->", OUT, flush=True)
