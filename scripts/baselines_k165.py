"""
Judge experiment (faithfulness / informativeness) at K = 165 groups, same setup as the K = 20 / 41 table.

    python scripts/baselines_k165.py prepare     # k-means / Ward partitions with K = 165 + c-TF-IDF keywords
    python scripts/baselines_k165.py summarize   # Qwen2.5-7B summary per cluster (parallel, resumable)
    python scripts/baselines_k165.py trees       # 2-level tree JSONs for src/evaluation/evaluate.py
    python scripts/baselines_k165.py table       # K = 165 (and K = 41 for reference) judge table

It reuses scripts/baselines.py (same embeddings, same prompt, same 8 central papers, same seeds).
Only the output folder and K change, so the K = 20 / 41 results in results/experiments/baselines are untouched.
Outputs: results/experiments/baselines_k165/
"""
import json, os, re, shutil, statistics as st, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import baselines as B  # noqa: E402

OLD = os.path.join(ROOT, "results", "experiments", "baselines")
B.OUT = os.path.join(ROOT, "results", "experiments", "baselines_k165")
os.makedirs(B.OUT, exist_ok=True)
P = B.P
TARGET_K = 165


def tree_info():
    levels = json.load(open(B.TREE))["levels"]
    papers = [{"id": n["id"], "prompt": n["prompt"]} for n in levels[0]["nodes"]]
    lv = min(range(1, len(levels)), key=lambda k: abs(len(levels[k]["nodes"]) - TARGET_K))
    return papers, {lv: len(levels[lv]["nodes"])}


B.tree_info = tree_info
B.LLM_LEVELS = tuple(tree_info()[1].keys())


def prepare():
    src = os.path.join(OLD, "paper_embeddings.npy")
    if os.path.exists(src) and not os.path.exists(P("paper_embeddings.npy")):
        shutil.copy(src, P("paper_embeddings.npy"))
        print("embeddings: copied from results/experiments/baselines")
    B.prepare()


def summarize(workers=16):
    from openai import OpenAI
    parts = json.load(open(P("partitions.json")))
    papers, ks = tree_info()
    X = np.load(P("paper_embeddings.npy"))
    client = OpenAI(api_key=os.environ.get("GEMMA_API_KEY", "DUMMY"),
                    base_url=os.environ.get("GEMMA_BASE_URL", "http://localhost:8000/v1"), timeout=300, max_retries=3)
    model = os.environ.get("GEMMA_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    path = P("summaries.json")
    done = json.load(open(path)) if os.path.exists(path) else {}
    jobs = []
    for method in ("kmeans", "ward"):
        for K in (str(k) for k in ks.values()):
            labels = np.array(parts[method][K])
            for c in range(int(K)):
                key = f"{method}|{K}|{c}"
                if key in done:
                    continue
                idx = np.where(labels == c)[0]
                cen = X[idx].mean(axis=0); cen /= max(np.linalg.norm(cen), 1e-12)
                rep = idx[np.argsort(-(X[idx] @ cen))[:B.N_REP]]
                jobs.append((key, rep, len(idx)))
    print(f"summaries: {len(done)} cached, {len(jobs)} to write", flush=True)

    def one(job):
        key, rep, size = job
        docs = "\n\n".join(f"Abstract {i + 1}: {papers[j]['prompt'][:1500]}" for i, j in enumerate(rep))
        for attempt in range(5):
            try:
                r = client.chat.completions.create(model=model, max_tokens=512, messages=[
                    {"role": "system", "content": B.SYSTEM},
                    {"role": "user", "content": B.PROMPT.format(n=len(rep), docs=docs)}])
                raw = r.choices[0].message.content.strip()
                mm = re.search(r"\(start\)(.*?)\(end\)", raw, re.I | re.S)
                return key, {"summary": (mm.group(1) if mm else raw).strip(),
                             "rep_papers": [int(papers[j]["id"]) for j in rep], "size": int(size)}
            except Exception as e:
                print(f"[LLM-ERROR] {key}: {e} (attempt {attempt + 1})", flush=True); time.sleep(10)
        raise RuntimeError(f"7B server failed 5 times on {key}")

    with ThreadPoolExecutor(workers) as ex:
        for n, fut in enumerate(as_completed([ex.submit(one, j) for j in jobs]), 1):
            key, val = fut.result()
            done[key] = val
            if n % 20 == 0 or n == len(jobs):
                B.atomic_json(done, path)
                print(f"  {n}/{len(jobs)} summaries", flush=True)
    B.atomic_json(done, path)
    print(f"summaries: {len(done)} in {path}")


# ------------------------------------------------------------------ table
def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return (round(st.mean(xs), 4), len(xs)) if xs else (None, 0)


def _level_scores(eval_path, tree_path, k_target):
    """mean faithfulness1 / informativeness1 over the nodes of the tree level with k_target nodes"""
    if not (os.path.exists(eval_path) and os.path.exists(tree_path)):
        return None
    try:
        levels = json.load(open(tree_path))["levels"]
    except Exception:
        return None
    lv = min(range(1, len(levels)), key=lambda k: abs(len(levels[k]["nodes"]) - k_target))
    try:
        ev = json.load(open(eval_path))["levels"][lv]["nodes"]
    except Exception:
        return None
    f, nf = _mean(n.get("faithfulness1") for n in ev)
    i, ni = _mean(n.get("informativeness1") for n in ev)
    return {"level": lv, "K": len(levels[lv]["nodes"]), "faithfulness": f, "informativeness": i,
            "n_scored": nf, "n_nodes": len(ev)}


def table():
    R = lambda *a: os.path.join(ROOT, "results", *a)
    trees = [("COMPREHEND prompt (main tree)", R("UF_random_prompts_all_base_blossom.json"),
              R("eval_outputs", "UF_random_prompts_all_base_blossom_eval.json")),
             ("Level-aware prompt", R("experiments", "level_aware", "UF_random_prompts_all_base_blossom.json"),
              R("experiments", "level_aware", "eval_outputs", "UF_random_prompts_all_base_blossom_eval.json")),
             ("Centroid + level-aware", R("experiments", "centroid_la", "UF_random_prompts_all_base_blossom.json"),
              R("experiments", "centroid_la", "eval_outputs", "UF_random_prompts_all_base_blossom_eval.json"))]
    out = {}
    for K, folder in ((TARGET_K, B.OUT), (41, OLD)):
        rows = []
        for name, t, e in trees:
            s = _level_scores(e, t, K)
            rows.append({"method": name, **(s or {"missing": True})})
        for m, rep, label in (("kmeans", "llm", "k-means + LLM summary"), ("ward", "llm", "Ward + LLM summary"),
                              ("kmeans", "keywords", "k-means + keywords")):
            kk = K
            if K == TARGET_K:
                kk = tree_info()[1][B.LLM_LEVELS[0]]
            e = os.path.join(folder, "eval_outputs", f"{m}_K{kk}_{rep}_eval.json")
            t = os.path.join(folder, f"{m}_K{kk}_{rep}.json")
            s = _level_scores(e, t, kk)
            rows.append({"method": label, **(s or {"missing": True})})
        out[str(K)] = rows
    B.atomic_json(out, P("table_k165.json"))
    md = ["# Judge scores (Qwen2.5-3B), faithfulness / informativeness of group descriptions", ""]
    for K, rows in out.items():
        md += [f"## K = {K}", "", "| Description | K used | Faith. | Inform. | nodes scored |", "|---|---|---|---|---|"]
        for r in rows:
            if r.get("missing"):
                md.append(f"| {r['method']} | - | missing | missing | - |")
            else:
                md.append(f"| {r['method']} | {r['K']} (level {r['level']}) | {r['faithfulness']} | "
                          f"{r['informativeness']} | {r['n_scored']}/{r['n_nodes']} |")
        md.append("")
    open(P("table_k165.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    {"prepare": prepare, "summarize": summarize, "trees": B.trees, "table": table}.get(step, lambda: sys.exit(__doc__))()
