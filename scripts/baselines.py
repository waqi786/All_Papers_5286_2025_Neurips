"""
Step 3 - flat clustering baselines, evaluated with exactly the same metrics as the tree.

    python scripts/baselines.py prepare      # embeddings, k-means / Ward partitions, c-TF-IDF keywords   (CPU/GPU, no LLM)
    python scripts/baselines.py summarize    # one Qwen2.5-7B summary per cluster (vLLM, resumable)
    python scripts/baselines.py trees        # write each baseline as a 2-level tree JSON for src/evaluation/evaluate.py

Methods (all on the same all-mpnet-base-v2 paper embeddings as the tree):
  kmeans   - k-means (k-means++, 10 restarts, seed 42)
  ward     - agglomerative Ward clustering (a classic hierarchical baseline)
Cluster representations:
  llm      - Qwen2.5-7B common abstract of the 8 papers closest to the cluster centroid (BERTopic's
             "representative documents" idea), same style of prompt as the tree
  keywords - BERTopic-style c-TF-IDF keywords (top 10), written as "This work is about: ..."
The numbers of clusters K are the node counts of the main tree at levels 6-10, so every baseline
is compared with the tree level that has the same number of nodes.
Outputs: results/experiments/baselines/
"""
import json, os, re, sys, time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "results", "experiments", "baselines")
os.makedirs(OUT, exist_ok=True)
P = lambda *a: os.path.join(OUT, *a)
TREE = os.path.join(ROOT, "results", "UF_random_prompts_all_base_blossom.json")
LLM_LEVELS = (7, 8)            # tree levels whose node counts get LLM summaries + LLM evaluation
N_REP = 8                      # representative papers per cluster for the LLM summary


def atomic_json(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def tree_info():
    levels = json.load(open(TREE))["levels"]
    papers = [{"id": n["id"], "prompt": n["prompt"]} for n in levels[0]["nodes"]]
    L = len(levels) - 1
    ks = {k: len(levels[k]["nodes"]) for k in range(max(1, L - 6), L - 1)}      # e.g. levels 6..10
    return papers, ks


def prepare():
    papers, ks = tree_info()
    texts = [p["prompt"] for p in papers]
    emb_path = P("paper_embeddings.npy")
    if os.path.exists(emb_path):
        X = np.load(emb_path)
        print(f"embeddings: loaded {X.shape}")
    else:
        from sentence_transformers import SentenceTransformer
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        X = SentenceTransformer("all-mpnet-base-v2", device=dev).encode(texts, batch_size=64, show_progress_bar=True,
                                                                         convert_to_numpy=True)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        np.save(emb_path, X)
        print(f"embeddings: computed {X.shape} on {dev}")
    from sklearn.cluster import AgglomerativeClustering, KMeans
    parts = {"paper_ids": [p["id"] for p in papers], "tree_levels": {str(v): k for k, v in ks.items()}, "kmeans": {}, "ward": {}}
    for level, K in sorted(ks.items()):
        parts["kmeans"][str(K)] = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(X).tolist()
        parts["ward"][str(K)] = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X).tolist()
        print(f"K={K:3d} (tree level {level}): k-means + Ward done")
    # BERTopic-style c-TF-IDF keywords per cluster
    from sklearn.feature_extraction.text import CountVectorizer
    cv = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b")
    D = cv.fit_transform(texts)
    vocab = np.array(cv.get_feature_names_out())
    kw = {}
    for method in ("kmeans", "ward"):
        kw[method] = {}
        for K, labels in parts[method].items():
            labels = np.array(labels)
            C = np.vstack([np.asarray(D[labels == c].sum(axis=0)).ravel() for c in range(int(K))])
            tf = C / np.maximum(C.sum(axis=1, keepdims=True), 1)
            idf = np.log(1 + C.sum(axis=1).mean() / np.maximum(C.sum(axis=0), 1))
            score = tf * idf
            kw[method][K] = [vocab[np.argsort(-score[c])[:10]].tolist() for c in range(int(K))]
    parts["keywords"] = kw
    atomic_json(parts, P("partitions.json"))
    print(f"wrote {P('partitions.json')}")


SYSTEM = ("You are a scientific editor who writes concise, faithful summaries that generalize several scientific "
          "abstracts. Every claim must be supported by all of the abstracts.")
PROMPT = """You will be given {n} scientific abstracts from one cluster of papers. Your task is to generate a common Abstract C where Abstract C is implied by ALL of the abstracts. Every detail in Abstract C must be directly supported by all of them.

Rules:
- Abstract C must be a scientific summary sentence or paragraph, NOT a writing task, instruction, or request.
- If the abstracts share no specific finding, method, or topic, write ONE concise sentence capturing their shared broader research area.
- NEVER invent facts, methods, numbers, datasets, or findings not present in all abstracts.
- Begin your Abstract C with "This work" and wrap it as "(start) ... (end)".

{docs}

Now output Abstract C."""


def summarize():
    from openai import OpenAI
    parts = json.load(open(P("partitions.json")))
    papers, ks = tree_info()
    X = np.load(P("paper_embeddings.npy"))
    url = os.environ.get("GEMMA_BASE_URL", "http://localhost:8000/v1")
    model = os.environ.get("GEMMA_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    client = OpenAI(api_key=os.environ.get("GEMMA_API_KEY", "DUMMY"), base_url=url, timeout=300, max_retries=3)
    path = P("summaries.json")
    done = json.load(open(path)) if os.path.exists(path) else {}
    jobs = [(m, str(ks[lv])) for m in ("kmeans", "ward") for lv in LLM_LEVELS if lv in ks]
    total = sum(int(K) for _, K in jobs)
    from tqdm import tqdm
    bar = tqdm(total=total, desc="baseline summaries (7B)", mininterval=30)
    for method, K in jobs:
        labels = np.array(parts[method][K])
        for c in range(int(K)):
            key = f"{method}|{K}|{c}"
            if key in done:
                bar.update(1); continue
            idx = np.where(labels == c)[0]
            cen = X[idx].mean(axis=0); cen /= max(np.linalg.norm(cen), 1e-12)
            rep = idx[np.argsort(-(X[idx] @ cen))[:N_REP]]
            docs = "\n\n".join(f"Abstract {i + 1}: {papers[j]['prompt'][:1500]}" for i, j in enumerate(rep))
            for attempt in range(5):
                try:
                    r = client.chat.completions.create(model=model, max_tokens=512, messages=[
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": PROMPT.format(n=len(rep), docs=docs)}])
                    raw = r.choices[0].message.content.strip()
                    break
                except Exception as e:
                    print(f"[LLM-ERROR] {e} (attempt {attempt + 1})", flush=True); time.sleep(10)
            else:
                raise SystemExit("7B server failed 5 times - stopping (rerun to resume)")
            mm = re.search(r"\(start\)(.*?)\(end\)", raw, re.I | re.S)
            done[key] = {"summary": (mm.group(1) if mm else raw).strip(), "rep_papers": [int(papers[j]["id"]) for j in rep],
                         "size": int(len(idx))}
            atomic_json(done, path)
            bar.update(1)
    bar.close()
    print(f"summaries: {len(done)} in {path}")


def trees():
    parts = json.load(open(P("partitions.json")))
    sums = json.load(open(P("summaries.json"))) if os.path.exists(P("summaries.json")) else {}
    papers, ks = tree_info()
    leaf_level = {"level": 0, "nodes": [{"id": p["id"], "prompt": p["prompt"], "children": []} for p in papers]}
    made = []
    for lv in LLM_LEVELS:
        if lv not in ks:
            continue
        K = str(ks[lv])
        for method in ("kmeans", "ward"):
            labels = parts[method][K]
            for rep in ("llm", "keywords"):
                if rep == "keywords" and method != "kmeans":
                    continue
                nodes = []
                for c in range(int(K)):
                    kids = [parts["paper_ids"][i] for i, l in enumerate(labels) if l == c]
                    if rep == "llm":
                        s = sums.get(f"{method}|{K}|{c}", {}).get("summary")
                        if not s:
                            raise SystemExit(f"missing LLM summary {method} K={K} cluster {c} - run 'summarize' first")
                    else:
                        s = "This work is about: " + ", ".join(parts["keywords"][method][K][c]) + "."
                    nodes.append({"id": 1_000_000 + c, "prompt": s, "children": kids})
                name = f"{method}_K{K}_{rep}"
                atomic_json({"config": {"baseline": name, "tree_level_with_same_k": lv},
                             "levels": [leaf_level, {"level": 1, "nodes": nodes}]}, P(f"{name}.json"))
                made.append(P(f"{name}.json"))
    print("\n".join(made))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    {"prepare": prepare, "summarize": summarize, "trees": trees}.get(step, lambda: sys.exit(__doc__))()
