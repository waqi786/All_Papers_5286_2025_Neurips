"""Shared data loading and tests for the two "beat the baselines" experiments (full 5,286 papers).

  hybrid_tree.py : two new tree constructions for the upper levels (L5 and up) + intrusion test + navigation test
  nav_test.py    : navigation test on the existing trees and on Ward (nested) with LLM descriptions

Everything (paper order, embeddings, partitions of the baselines, cluster descriptions, intrusion items) is built
exactly as in ../full_intrusion_desc.py, so the numbers are comparable with analysis/full_intrusion_desc.md.
"""
import gzip, json, os, re, shutil, sys
from collections import defaultdict
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); FD = os.path.dirname(HERE); REPO = os.path.dirname(FD)
sys.path.insert(0, FD)
from tree_lib import Run, balanced_from          # noqa: E402
from desc_core import unit, cluster_prompt       # noqa: E402

OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
LEVELS = [3, 4, 5, 6, 7, 8, 9, 10]
OLD = os.path.join(REPO, "results", "UF_random_prompts_all_base_blossom.json")
NEW = os.path.join(FD, "runs", "full_a0.5", "results", "tree.json")
LA = os.path.join(REPO, "results", "experiments", "level_aware", "UF_random_prompts_all_base_blossom.json")
CACHE = os.path.join(FD, "analysis", "full_baseline_desc_cache.json")


def _tree_file(p):
    if os.path.exists(p): return p
    if os.path.exists(p + ".gz"):                                    # local copy is gzipped
        q = os.path.join(OUT, os.path.basename(os.path.dirname(os.path.dirname(p))) + "_tree.json")
        if not os.path.exists(q):
            with gzip.open(p + ".gz", "rb") as a, open(q, "wb") as b: shutil.copyfileobj(a, b)
        return q
    return None


def is_real_json(p):
    try:
        with open(p) as f: return f.read(1) == "{"
    except Exception: return False


def load():
    """Same paper order / embeddings / texts / areas as ../full_intrusion_desc.py."""
    df = pd.read_csv(os.path.join(REPO, "data", "neurips_all.csv")); df = df[df["num_reviews"] >= 3].reset_index(drop=True)
    np.random.seed(42); order = np.random.permutation(len(df))
    PID = {new_id: str(df.iloc[i]["paper_id"]).strip() for new_id, i in enumerate(order)}
    META = json.load(open(os.path.join(REPO, "data", "openreview_meta.json")))
    AREAS = sorted({v.get("primary_area") for v in META.values() if v.get("primary_area")})
    trees = {"old_a1": Run(None, tree_path=OLD, name="old_a1", cfg={}),
             "new_a0.5": Run(None, tree_path=_tree_file(NEW), name="new_a0.5", cfg={})}
    if is_real_json(LA):
        trees["la_prompt"] = Run(None, tree_path=LA, name="la_prompt", cfg={})
    leaf = trees["old_a1"].leaf_ids
    for t in trees.values():
        assert sorted(t.leaf_ids, key=str) == sorted(leaf, key=str)
        t.pos = {p: i for i, p in enumerate(leaf)}
    part = json.load(open(os.path.join(FD, "paper_emb", "partitions.json")))["paper_ids"]; row = {p: i for i, p in enumerate(part)}
    E = np.load(os.path.join(FD, "paper_emb", "paper_embeddings.npy")).astype(np.float64)
    X = E[[row[int(l)] if int(l) in row else row[l] for l in leaf]]
    txt = {n["id"]: n["prompt"] for n in trees["old_a1"].levels[0]["nodes"]}; texts = [txt[l] for l in leaf]
    K = {k: len(trees["old_a1"].levels[k]["nodes"]) for k in range(len(trees["old_a1"].levels))}
    return dict(trees=trees, leaf=leaf, X=X, texts=texts, K=K, AREAS=AREAS)


def baseline_partitions(D):
    """k-means, balanced k-means and Ward exactly as in ../full_intrusion_desc.py (labels after np.unique)."""
    from sklearn.cluster import KMeans, AgglomerativeClustering
    X, P = D["X"], {}
    for k in LEVELS:
        base = D["trees"]["old_a1"].labels(k); Kk = int(base.max() + 1)
        km = KMeans(n_clusters=Kk, n_init=10, random_state=42).fit(X)
        raw = {"old_a1": base, "new_a0.5": D["trees"]["new_a0.5"].labels(k), "kmeans": km.labels_,
               "balanced_kmeans": balanced_from(X, km, np.bincount(base)),
               "ward": AgglomerativeClustering(n_clusters=Kk, linkage="ward").fit_predict(X)}
        for m, r in raw.items(): P[(m, k)] = np.unique(r, return_inverse=True)[1]
        print("baselines level", k, "K", Kk, flush=True)
    return P


# ------------------------------------------------------------------ intrusion test (same as ../full_intrusion_desc.py)
MAX_CL, DRAWS, CHARS, NBOOT = 30, 4, 450, 2000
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

_brng = np.random.default_rng(1)
def ci(v):
    v = np.array(v); b = _brng.choice(v, (NBOOT, len(v))).mean(1); return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

def intrusion(llm, sp, texts, parts, desc, own):
    """parts[(m,k)] -> labels; desc(m,k,c) -> LLM description; own[(m,k)] -> list of own node sentences (trees only)."""
    jobs = []
    for (m, k), lab in parts.items():
        for it in make_items(lab, 7000 + k):
            jobs.append(((m, k, "papers_only"), iprompt(it, texts), it["answer"]))
            jobs.append(((m, k, "llm_description"), iprompt(it, texts, desc(m, k, it["cluster"])), it["answer"]))
            if (m, k) in own: jobs.append(((m, k, "own_summary"), iprompt(it, texts, own[(m, k)][it["cluster"]]), it["answer"]))
    print(len(jobs), "intrusion prompts", flush=True)
    outs = llm.chat([j[1] for j in jobs], sp, use_tqdm=False)
    acc = defaultdict(list); bad = 0
    for (key, _, ans), o in zip(jobs, outs):
        mm = re.search(r"[1-5]", o.outputs[0].text); bad += mm is None
        acc[key].append(int(mm is not None and int(mm.group()) == ans))
    return acc, bad, len(jobs)


# ------------------------------------------------------------------ navigation test
NAV_N, NAV_SEED, NAV_TOP = 300, 2026, 10
def nested_children(parts_m):
    """parts_m[k] = labels at level k. Returns kids[k][c] = clusters at level k-1 inside cluster c of level k."""
    kids = {}
    for k in sorted(parts_m):
        if k - 1 not in parts_m: continue
        hi, lo = parts_m[k], parts_m[k - 1]; d = defaultdict(set); bad = 0
        for c in range(lo.max() + 1):
            par = np.bincount(hi[lo == c]); p = int(par.argmax()); d[p].add(c); bad += int(par.max() != par.sum())
        if bad: print(f"  WARNING: {bad} clusters at level {k-1} are not nested in level {k}", flush=True)
        kids[k] = {c: sorted(v) for c, v in d.items()}
    return kids

def nav_prompt(paper, opts):
    body = "\n".join(f"Option {i+1}: {o}" for i, o in enumerate(opts))
    return [{"role": "user", "content":
             f"Here is a research paper:\n\n{ptxt(paper)}\n\nThe papers of a conference are organized into topic groups. "
             f"Which of the following topic groups does this paper belong to?\n\n{body}\n\n"
             f"Answer with the option number only (1-{len(opts)})."}]

def navigation(llm, sp, texts, methods):
    """methods[name] = (parts_m {k: labels}, descf(k, c) -> text). Start: choose among all groups of level NAV_TOP,
    then go down one level at a time among the sub-groups of the chosen group, until level 3.
    Returns per method: full-path success, mean depth reached, per-step accuracy."""
    rng = np.random.default_rng(NAV_SEED); papers = rng.choice(len(texts), NAV_N, replace=False)
    res = {}
    for name, (parts_m, descf) in methods.items():
        kids = nested_children(parts_m); top = max(parts_m); low = min(parts_m)
        state = {int(p): ("go", top, list(range(parts_m[top].max() + 1))) for p in papers}
        step_ok = defaultdict(list); depth = {int(p): 0 for p in papers}
        while True:
            go = [s[1] for s in state.values() if s[0] == "go"]
            if not go: break
            k = max(go); act = [p for p, s in state.items() if s[0] == "go" and s[1] == k]
            outs = llm.chat([nav_prompt(texts[p], [descf(k, c) for c in state[p][2]]) for p in act], sp, use_tqdm=False)
            for p, o in zip(act, outs):
                opts = state[p][2]; mm = re.search(r"\d+", o.outputs[0].text)
                pick = int(mm.group()) - 1 if mm else -1
                ok = 0 <= pick < len(opts) and opts[pick] == int(parts_m[k][p])
                step_ok[k].append(int(ok))
                if not ok: state[p] = ("fail", k, None); continue
                depth[p] += 1; cur, kk = opts[pick], k
                while True:                              # go down; skip levels with a single sub-group
                    if kk == low: state[p] = ("done", kk, None); break
                    ch = kids[kk].get(cur, [])
                    if len(ch) > 1: state[p] = ("go", kk - 1, ch); break
                    if not ch: state[p] = ("done", kk, None); break
                    cur, kk = ch[0], kk - 1; depth[p] += 1
        succ = [int(state[int(p)][0] == "done") for p in papers]
        res[name] = dict(success=float(np.mean(succ)), success_ci=ci(succ), mean_levels_correct=float(np.mean(list(depth.values()))),
                         steps={str(k): [float(np.mean(v)), len(v)] for k, v in sorted(step_ok.items(), reverse=True)},
                         n_papers=len(papers), top_level=top, low_level=low)
        print(f"navigation {name}: success {res[name]['success']:.3f}", flush=True)
    return res


def vllm(gpu=0.85):
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM, SamplingParams
    llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=gpu, seed=0)
    return llm, SamplingParams


def summarize(name, acc, levels, methods, conds):
    S = {}
    for c, _ in conds:
        for m, _ in methods:
            v = [x for k in levels for x in acc.get((m, k, c), [])]
            if v: S[f"{m}|{c}"] = dict(acc=float(np.mean(v)), n=len(v), ci=ci(v),
                                     levels={str(k): float(np.mean(acc[(m, k, c)])) for k in levels if acc.get((m, k, c))})
    return S
