# Kaggle version of neurips5286_full_alpha0.5/full_intrusion_desc.py (paper-intrusion test with text descriptions,
# full 5,286 papers). Settings: GPU T4 x2, Internet ON. Add the uploaded dataset (intrusion_kaggle.tgz) as input.
# Uses the EXACT partitions saved on HPC (full_intrusion_desc_partitions.npz) and the cached descriptions, so nothing is
# re-clustered here. Same items, prompts, model (Qwen2.5-7B-Instruct, greedy) and tables as the HPC script.
# Only difference: fp16 on 2x T4 instead of bf16 on one A100.
import subprocess, sys, os, glob, tarfile
if not os.environ.get("NO_PIP"): subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.11.0"], check=True)
src = glob.glob("/kaggle/input/**/intrusion_kaggle.tgz", recursive=True)
W = "/kaggle/working/ik"; os.makedirs(W, exist_ok=True)
if src: tarfile.open(src[0]).extractall(W)
else: os.system(f"cp -r /kaggle/input/*/* {W}/")          # if Kaggle already unpacked the archive
B = glob.glob(f"{W}/**/tree_lib.py", recursive=True)[0].rsplit("/", 1)[0]; sys.path.insert(0, B); print("files in", B, os.listdir(B))

import json, re
from collections import defaultdict
import numpy as np
from tree_lib import Run
LEVELS = [3, 4, 5, 6, 7, 8, 9, 10]; MAX_CL = 30; DRAWS = 4; CHARS = 450; NBOOT = 2000
METHODS = [("old_a1", "Old tree (a=1)"), ("new_a0.5", "New tree (a=0.5)"), ("kmeans", "k-means"), ("balanced_kmeans", "Balanced k-means"), ("ward", "Ward")]
COND = [("papers_only", "Papers only"), ("llm_description", "With LLM description (same for all methods)"), ("own_summary", "With the tree's own summary (reference)")]
trees = {"old_a1": Run(None, tree_path=f"{B}/UF_random_prompts_all_base_blossom.json", name="old_a1", cfg={}),
         "new_a0.5": Run(None, tree_path=f"{B}/tree.json", name="new_a0.5", cfg={})}
leaf = trees["old_a1"].leaf_ids
for t in trees.values(): t.pos = {p: i for i, p in enumerate(leaf)}
txt = {n["id"]: n["prompt"] for n in trees["old_a1"].levels[0]["nodes"]}; texts = [txt[l] for l in leaf]
Z = np.load(f"{B}/full_intrusion_desc_partitions.npz"); parts = {tuple(k.split("|")[:2]) + (int(k.split("|")[2]),): Z[k] for k in Z.files}
LEVELS = sorted({k for (_, _, k) in parts}); print("levels", LEVELS)
own = {}
for k in LEVELS:
    for m, t in trees.items():
        u, lab = np.unique(t.labels(k), return_inverse=True)
        assert (lab == parts[("s0", m, k)]).all(), f"tree partition mismatch {m} {k}"
        d = t.descriptions(k); own[("s0", m, k)] = [d[int(x)] for x in u]
cache = json.load(open(f"{B}/full_baseline_desc_cache.json"))
for (s, m, k), lab in parts.items(): assert all(f"{m}|{k}|{c}" in cache for c in range(lab.max() + 1)), (m, k)
print(len(parts), "partitions loaded, all descriptions present", flush=True)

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
def iprompt(it, desc=None):
    head = "Below are five research papers. Four of them belong to the same research group and one does not."
    if desc: head += f"\nThe group is described as: \"{desc}\""
    body = "\n\n".join(f"Paper {i+1}: {ptxt(texts[p])}" for i, p in enumerate(it["papers"]))
    return [{"role": "user", "content": f"{head}\n\n{body}\n\nWhich paper does NOT belong to the group? Answer with the number only (1-5)."}]
jobs = []
for (s, m, k), lab in sorted(parts.items(), key=lambda x: (x[0][2], [mm for mm, _ in METHODS].index(x[0][1]))):
    for it in make_items(lab, 7000 + k):
        jobs.append(((s, m, k, "papers_only"), iprompt(it), it["answer"]))
        jobs.append(((s, m, k, "llm_description"), iprompt(it, cache[f"{m}|{k}|{it['cluster']}"]), it["answer"]))
        if (s, m, k) in own: jobs.append(((s, m, k, "own_summary"), iprompt(it, own[(s, m, k)][it["cluster"]]), it["answer"]))
print(len(jobs), "intrusion prompts", flush=True)

from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", dtype="half", tensor_parallel_size=2, max_model_len=4096, gpu_memory_utilization=0.90, seed=0)
outs = llm.chat([j[1] for j in jobs], SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=True)
acc = defaultdict(list); bad = 0
for (key, _, ans), o in zip(jobs, outs):
    mm = re.search(r"[1-5]", o.outputs[0].text); bad += mm is None; acc[key].append(int(mm is not None and int(mm.group()) == ans))

def pooled(m, cond, k=None): return [x for kk in LEVELS if k in (None, kk) for x in acc.get(("s0", m, kk, cond), [])]
brng = np.random.default_rng(1)
def ci(v): v = np.array(v); b = brng.choice(v, (NBOOT, len(v))).mean(1); return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
SUM = {}
for cond, _ in COND:
    for m, _ in METHODS:
        v = pooled(m, cond)
        if v: SUM[f"{m}|{cond}"] = dict(acc=float(np.mean(v)), n=len(v), ci=ci(v), levels={k: float(np.mean(pooled(m, cond, k))) for k in LEVELS})
gain = {m: SUM[f"{m}|llm_description"]["acc"] - SUM[f"{m}|papers_only"]["acc"] for m, _ in METHODS}
OUT = "/kaggle/working"
json.dump(dict(n_prompts=len(jobs), unparsed=bad, hardware="Kaggle 2x T4, fp16", summary=SUM, gain=gain,
               accuracy={"|".join(map(str, k)): [float(np.mean(v)), len(v)] for k, v in acc.items()}), open(f"{OUT}/full_intrusion_desc.json", "w"), indent=1)
L = ["# Paper-intrusion test with text descriptions for every method (full 5,286 papers)", "",
     "Qwen2.5-7B-Instruct (greedy) finds the intruder among 5 papers (4 from one cluster + 1 from another). Chance = 0.20.",
     "Same items in every condition. Levels L3-L10, up to 30 clusters per level, 4 items per cluster.",
     f"{len(jobs)} prompts, {bad} unparsed (counted wrong). Partitions and descriptions taken from the HPC run (cache check passed in job 22427886). Run on Kaggle 2x T4 (fp16).", ""]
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
open(f"{OUT}/full_intrusion_desc.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
