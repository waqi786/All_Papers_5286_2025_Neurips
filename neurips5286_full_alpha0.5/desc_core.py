"""Shared code for Prof. Chang's description metric on ALL methods (trees and k-means / balanced k-means / Ward).

Baselines have no descriptions, so every cluster of every method gets a description written by the SAME model
(Qwen2.5-7B-Instruct, greedy) from the SAME input: the (up to) 20 member papers closest to the cluster centroid.
The two trees are described the same way ("flat" descriptions), so all five methods are compared under identical
conditions. The trees' own hierarchical node summaries are reported separately for reference.

Metric (Prof. Chang): mean_c sum_g p(g|c) cos(desc_c, name_g); g = 13 OpenReview primary areas.
Also: shuffled baseline (descriptions swapped among the clusters of a level, 1,000 times) and excess = metric - shuffled.
"""
import json, os
import numpy as np

N_PAPERS = 20; CHARS = 350; MAX_TOK = 120; BATCH = 600; NPERM = 1000

def unit(M):
    M = np.asarray(M, dtype=np.float64); return M / np.linalg.norm(M, axis=1, keepdims=True)

def short(t):
    t = " ".join(str(t).split()); return t[:CHARS] + ("..." if len(t) > CHARS else "")

def cluster_prompt(idx, X, texts):
    c = unit(X[idx].mean(0, keepdims=True))[0]
    take = idx[np.argsort(-(unit(X[idx]) @ c))][:N_PAPERS]
    body = "\n\n".join(f"Paper {i+1}: {short(texts[p])}" for i, p in enumerate(take))
    return [{"role": "user", "content":
             f"Here are research papers that were grouped together ({len(idx)} papers in the group; the {len(take)} most typical ones are shown):\n\n"
             f"{body}\n\nWrite a short description (2-3 sentences) of the common research topic of this group. Write only the description."}]

def generate(jobs, cache_path, model_name="Qwen/Qwen2.5-7B-Instruct"):
    """jobs: dict key -> messages. Results are cached in cache_path after every batch (resumable)."""
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    todo = [k for k in jobs if k not in cache]
    print(f"{len(jobs)} descriptions, {len(cache)} cached, {len(todo)} to generate", flush=True)
    if todo:
        from vllm import LLM, SamplingParams
        llm = LLM(model=model_name, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.85, seed=0)
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOK)
        for i in range(0, len(todo), BATCH):
            part = todo[i:i + BATCH]
            outs = llm.chat([jobs[k] for k in part], sp, use_tqdm=False)
            for k, o in zip(part, outs): cache[k] = o.outputs[0].text.strip()
            json.dump(cache, open(cache_path + ".tmp", "w")); os.replace(cache_path + ".tmp", cache_path)
            print(f"  generated {min(i + BATCH, len(todo))}/{len(todo)}", flush=True)
    return cache

def sir_scores(lab, D, A, GN, n_areas, rng):
    K = int(lab.max() + 1); P = np.zeros((K, n_areas))
    for c, a in zip(lab, A): P[c, a] += 1
    P /= P.sum(1, keepdims=True); S = D @ GN.T
    m = float((P * S).sum(1).mean())
    null = np.array([(P * S[rng.permutation(K)]).sum(1).mean() for _ in range(NPERM)])
    return dict(sir_metric=m, sir_random=float(null.mean()), sir_excess=float(m - null.mean()),
                contrastive=float(((P * S).sum(1) - S.mean(1)).mean()), top1_area=float(np.mean(S.argmax(1) == P.argmax(1))), K=K)
