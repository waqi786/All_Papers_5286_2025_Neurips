from __future__ import annotations
import sys as _sys, os as _os
_os.environ.setdefault('PYTHONUNBUFFERED', '1')
try:
    _sys.stdout.reconfigure(line_buffering=True)
    _sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass
import sys
import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import time
import networkx as nx
from tree import Tree
from typing import Optional
from openai import OpenAI
import json
import re
import torch

# --- refusal/template detector (only when the prompt STARTS like a refusal) ---
_REFUSAL_START_PATTERNS = [
    r"^\s*i\s*apologize\b",                 # "I apologize ..."
    r"^\s*i(?:'|’)m\s*sorry\b",            # "I'm sorry ..."
    r"^\s*i\s*am\s*sorry\b",              # "I am sorry ..."
    r"^\s*i\s*(?:can(?:not|'t))\b",        # "I cannot / I can't ..."
    r"^\s*i\s*(?:will\s*not|won't)\b",    # "I will not / I won't ..."
    r"^\s*i\s*(?:do\s*not|don't)\s*feel\s*(?:comfortable|able)\b",  # "I don't feel comfortable ..."
    r"^\s*as\s+an\s+ai\b.*\b(?:can(?:not|'t)|will\s*not|won't)\b", # "As an AI, I cannot ..."
    r"^\s*this\s+request\b.*\b(?:violates|goes\s+against)\b.*\b(policy|guidelines)\b",
]
def _starts_with_refusal(text: str) -> bool:
    if not text:
        return False
    t = str(text).strip()
    for pat in _REFUSAL_START_PATTERNS:
        if re.search(pat, t, re.IGNORECASE):
            return True
    return False


try:
    from retrieval.topk_graph import build_topk_graph
except ImportError:
    from topk_graph import build_topk_graph
# Shared OpenAI client dynamic initialization in functions

# ---- Embedding device / VRAM knobs ----
USE_CUDA = False  # set True to use GPU if available
EMBED_BATCH_SIZE = 64  # lower this (e.g., 16/32) if you hit CUDA OOM; raise on CPU

mainIdeaExtractPrompt = (
    """
    "You will be given a text. Extract the single most important main idea in one short sentence."
    "Return only that sentence."
    "Text:\n{txt}"
    """
)

mainIdeaExtractBatchPrompt = (
    """
You will be given a JSON object with key \"texts\" whose value is an array of texts.
For EACH text, extract the single most important main idea in ONE short sentence.

Output MUST be a JSON array of strings, same length and same order as the input texts.
Do NOT include any extra keys or commentary.

Input JSON:\n{payload}
    """
)

def _extract_main_idea_llm(text, batch_size: int = 8, llm_model_name: str = "gemma", api_keys: dict = None):
    """Ask the local 7B model (vLLM) for the main idea.
    - text is a string -> returns one string.
    - text is a list   -> returns a list of strings (batched through a JSON prompt).
    """
    if llm_model_name not in ("gemma", "gemma_eval"):
        raise ValueError(f"Unknown llm_model_name: {llm_model_name}")
    ep = api_keys[llm_model_name]
    model = ep.get("model", "Qwen/Qwen2.5-7B-Instruct")

    def _client():
        return OpenAI(timeout=120.0, max_retries=3, api_key=ep["api_key"], base_url=ep["base_url"])

    if isinstance(text, list):
        if not text:
            return []
        out: list[str] = []
        for start in range(0, len(text), batch_size):
            print(f"Extracting main ideas for batch {start} to {min(start + batch_size, len(text))}...")
            chunk = text[start:start + batch_size]
            payload = json.dumps({"texts": chunk}, ensure_ascii=False)
            print("[PROGRESS] LLM call at " + time.strftime("%H:%M:%S"), flush=True)
            _t0 = time.time()
            resp = _client().chat.completions.create(
                model=model,
                stop=["<end_of_turn>"],
                messages=[
                    {"role": "system", "content": "You are a professional editor. Follow instructions exactly."},
                    {"role": "user", "content": mainIdeaExtractBatchPrompt.format(payload=payload)},
                ],
            )
            raw = resp.choices[0].message.content.strip()
            print("[PROGRESS] LLM done in %.1fs" % (time.time() - _t0), flush=True)
            parsed = None
            try:
                j = json.loads(raw)
                if isinstance(j, list) and all(isinstance(x, str) for x in j):
                    parsed = j
            except Exception:
                parsed = None
            if parsed is None:
                parsed = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            if len(parsed) != len(chunk):
                parsed = (parsed + [""] * len(chunk))[:len(chunk)]
            out.extend([s.strip() for s in parsed])
        return out

    print("[PROGRESS] LLM call at " + time.strftime("%H:%M:%S"), flush=True)
    _t0 = time.time()
    resp = _client().chat.completions.create(
        model=model,
        stop=["<end_of_turn>"],
        messages=[
            {"role": "system", "content": "You are a professional editor. Read the following prompt carefully and respond to the best of your ability."},
            {"role": "user", "content": mainIdeaExtractPrompt.format(txt=text)},
        ],
    )
    _result = resp.choices[0].message.content.strip()
    print("[PROGRESS] LLM done in %.1fs" % (time.time() - _t0), flush=True)
    return _result


def load_model(model_name='all-mpnet-base-v2', *, use_cuda: bool = False):
    device = "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
    print(f"Loading SentenceTransformer model: {model_name} on device={device} (USE_CUDA={use_cuda}, cuda_available={torch.cuda.is_available()})")
    m = SentenceTransformer(model_name, device=device)
    # Keep explicit `.to(...)` style, but don't fail if unsupported
    try:
        m = m.to(device)
    except Exception:
        pass
    return m

def generate_embeddings(model, corpus_sentences, embedding_cache_path):
    # print("Encoding the corpus. This might take a while...")
    # corpus_embeddings = model.encode(corpus_sentences, show_progress_bar=True, convert_to_numpy=True)
    corpus_embeddings = model.encode(
        corpus_sentences,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    denom = np.linalg.norm(corpus_embeddings, axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    corpus_embeddings = corpus_embeddings / denom
    
    print("Storing embeddings on disk...")
    os.makedirs(os.path.dirname(embedding_cache_path), exist_ok=True)
    with open(embedding_cache_path, "wb") as fOut:
        pickle.dump({'sentences': corpus_sentences, 'embeddings': corpus_embeddings}, fOut)  
    print("Embeddings stored successfully")
    return corpus_sentences, corpus_embeddings

def load_embeddings(embedding_cache_path):
    print("Loading precomputed embeddings...")
    with open(embedding_cache_path, "rb") as fIn:
        cache_data = pickle.load(fIn)
    print("Embeddings loaded successfully")
    return cache_data['sentences'], cache_data['embeddings']



# ---------------------------------------------------------------- MATCH_ON=centroid (experiment)
_PAPER_EMB = {}


def _centroid_embeddings(tree, level, active_idxs):
    """mean (normalized) paper embedding of every active node, in the order of active_idxs"""
    if not _PAPER_EMB:
        import json as _js
        base = os.path.join(os.environ.get("PAPER_EMB_DIR", "results/experiments/baselines"))
        ids = _js.load(open(os.path.join(base, "partitions.json")))["paper_ids"]
        E = np.load(os.path.join(base, "paper_embeddings.npy"))
        _PAPER_EMB.update({pid: E[i] for i, pid in enumerate(ids)})
    by_id = {n.id: n for lv in tree.levels for n in lv.nodes}
    out = []
    for idx in active_idxs:
        stack, vecs = [level.nodes[idx].id], []
        while stack:
            u = stack.pop()
            if u in _PAPER_EMB and not (by_id.get(u) and by_id[u].children):
                vecs.append(_PAPER_EMB[u])
            else:
                stack.extend(by_id[u].children or [])
        v = np.mean(vecs, axis=0)
        out.append(v / max(np.linalg.norm(v), 1e-12))
    return np.vstack(out)


def get_nearest_neighbors_blossom(
    tree: Tree,
    level_idx: int,
    model_name: str = 'all-mpnet-base-v2',
    *,
    use_custom_score: bool = True,
    custom_threshold: Optional[float] = None,
    llm_model_name: str = "gemma",
    api_keys: dict = None,
):
    model = load_model(model_name, use_cuda=USE_CUDA)
    level = tree.levels[level_idx]

    level_is_zero = getattr(tree.levels[level_idx], "level", level_idx) == 0
    # Apply custom scoring only on leaf level when enabled via `use_custom_score`.
    do_custom = bool(use_custom_score) and level_is_zero

    print("do_custom: ", do_custom)
    print("level_is_zero: ", level_is_zero)

    active_idxs = []                      # ← node indexes, not sheet rows
    corpus_sentences = []

    print("\nProcessing rows:")
    for idx, node in enumerate(level.nodes):
        if not node.alive:
            continue 
        val = node.prompt
        # print(f"Idx {idx}, Value: {val}")
        if val:
            if str(val).startswith("Error:"):
                continue
                # print(f"Skipping row {row} due to Error: prefix")
            else:
                # Flag-only: prompt starts like a refusal/template, but DO NOT exclude yet
                if _starts_with_refusal(val):
                    level.nodes[idx].summary_blocked = True
                active_idxs.append(idx)
                corpus_sentences.append(val)
                # print(f"Added row {row} to active_rows")

    print(f"\nTotal active rows: {len(active_idxs)}")
    print(f"Active row numbers: {active_idxs}")
    # print(f"Corpus sentences: {corpus_sentences}\n")
    
    embedding_cache_path = f'{os.environ.get("EMBED_CACHE_DIR", "outputs")}/{model_name.replace("/", "_")}_embeddings.pkl'

    # corpus_sentences, corpus_embeddings = generate_embeddings(model, corpus_sentences, embedding_cache_path)

    print(f'[PHASE] Loading embeddings from {embedding_cache_path}', flush=True)
    corpus_sentences, corpus_embeddings = load_embeddings(embedding_cache_path)
    print(f'[PHASE] Loaded {len(corpus_sentences)} sentences', flush=True)
    if os.environ.get("MATCH_ON") == "centroid" and not level_is_zero:
        corpus_embeddings = _centroid_embeddings(tree, level, active_idxs)
        print(f"[PHASE] MATCH_ON=centroid: {len(active_idxs)} nodes matched by the mean embedding of their papers", flush=True)
    
    num_sentences = len(corpus_sentences)
    print(f'[PHASE] Computing similarity matrix {num_sentences}x{num_sentences}', flush=True)
    similarity_matrix = np.matmul(corpus_embeddings, corpus_embeddings.T)  # cosine similarity since normalized

    # ---- leaf-aware similarity (leafaware_256 experiment) ----
    _alpha_env = os.environ.get("ALPHA", "1")
    if not level_is_zero and _alpha_env not in ("1", "1.0"):
        _a = max(0.0, 1.0 - level_idx / 8.0) if _alpha_env == "adaptive" else float(_alpha_env)
        _leaf = _centroid_embeddings(tree, level, active_idxs)
        assert _leaf.shape[0] == similarity_matrix.shape[0], (_leaf.shape, similarity_matrix.shape)
        similarity_matrix = _a * similarity_matrix + (1.0 - _a) * np.matmul(_leaf, _leaf.T)
        print(f"[LEAF-AWARE] level {level_idx}: sim = {_a:.3f} * cos(text) + {1 - _a:.3f} * cos(mean leaf emb), "
              f"{similarity_matrix.shape[0]} nodes", flush=True)

    # ===== GRAPH BUILD (dense or top-K, controlled by BLOSSOM_TOP_K) =====
    print(f"[PHASE] Building similarity graph for {num_sentences} nodes", flush=True)
    G = build_topk_graph(similarity_matrix)

            
    print("\nRunning blossom algorithm")
    print('[PHASE] Running blossom max_weight_matching (this is the slow O(N^3) step — patience)', flush=True)
    import time as _t_mod
    _b_t0 = _t_mod.time()
    matching = nx.algorithms.matching.max_weight_matching(G, maxcardinality=True)
    print(f'[PHASE] Blossom done in {_t_mod.time()-_b_t0:.1f}s — {len(matching)} pairs matched', flush=True)
    # print(f"Matching pairs: {matching}")
    
    idx_mapping = {i: active_idxs[i] for i in range(len(active_idxs))}
    print(f"\nID mapping: { {i: level.nodes[j].id for i, j in idx_mapping.items()} }")

    # ---- leaf-only custom idea similarity (batched) ----
    idea_embeddings = None
    if do_custom:
        local_texts = [level.nodes[idx_mapping[i]].prompt for i in range(len(active_idxs))]
        ideas = _extract_main_idea_llm(local_texts, batch_size=8, llm_model_name=llm_model_name, api_keys=api_keys)
        idea_embeddings = model.encode(
            ideas,
            batch_size=EMBED_BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        denom = np.linalg.norm(idea_embeddings, axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        idea_embeddings = idea_embeddings / denom

    # --- Handle unmatched nodes (virtual dummy pairing) -------------------
    # Blossom on an odd count leaves exactly one local index unmatched.
    # We flag it as paired-with-dummy and keep it alive so it promotes upward,
    # but we set match=None so downstream summary generation can skip it.
    all_local = set(range(len(active_idxs)))
    used_local = set()
    for a, b in matching:
        used_local.add(a)
        used_local.add(b)
    unmatched_local = sorted(all_local - used_local)

    for k in unmatched_local:
        real_idx = idx_mapping[k]
        n = level.nodes[real_idx]
        n.match = None                      # no real partner; treated as dummy-paired
        n.text_similarity = None
        n.idea_similarity = None
        n.score = None
        n.score2 = None
        n.alive = True                      # must remain alive to promote upward
        n.unmatched = True
        # (Promotion will use n.summary or fall back to n.prompt.)

    if unmatched_local:
        print(f"Unmatched (dummy-paired) nodes at level {level_idx}: {[idx_mapping[k] for k in unmatched_local]}")

    print("\nWriting results:")
    for i, j in matching:
        idx_i = idx_mapping[i]
        idx_j = idx_mapping[j]

        # Flag-only: if either child prompt starts like a refusal, mark for next-level summary flagging
        if _starts_with_refusal(level.nodes[idx_i].prompt) or _starts_with_refusal(level.nodes[idx_j].prompt):
            level.nodes[idx_i].next_summary_flagged = True
            level.nodes[idx_j].next_summary_flagged = True
        sim_score = float(similarity_matrix[i][j])

        # decide winner / loser – keep the lower index alive for stability
        if idx_i < idx_j:
            winner_idx, loser_idx = idx_i, idx_j
        else:
            winner_idx, loser_idx = idx_j, idx_i

        # Default values
        idea_sim = None
        custom_score = sim_score

        # Always compute main-idea similarity for leaf nodes (no threshold).
        if do_custom and idea_embeddings is not None:
            try:
                idea_sim = float(np.dot(idea_embeddings[i], idea_embeddings[j]))
                custom_score = float(sim_score) + idea_sim
            except Exception as e:
                # Keep graceful fallback; do not fail the pairing step
                print(f"[custom_score] Skipping idea similarity due to error: {e}")

        # Use custom score in place of sim_score for leaf nodes; otherwise keep sim_score.
        assigned_score = custom_score if do_custom else sim_score

        print(f"Pair: Node {level.nodes[winner_idx].id} (row {winner_idx}) ↔ Node {level.nodes[loser_idx].id} (row {loser_idx}) | "
              f"Text Sim: {sim_score:.4f} | Idea Sim: {idea_sim if idea_sim is not None else 'N/A'} | "
              f"Assigned Score: {assigned_score:.4f}")

        level.nodes[winner_idx].match = loser_idx
        level.nodes[winner_idx].score = sim_score
        level.nodes[winner_idx].score2 = assigned_score
        level.nodes[winner_idx].alive = True
        level.nodes[winner_idx].text_similarity = sim_score
        level.nodes[winner_idx].idea_similarity = idea_sim

        level.nodes[loser_idx].match = winner_idx
        level.nodes[loser_idx].score = sim_score
        level.nodes[loser_idx].score2 = assigned_score
        level.nodes[loser_idx].alive = False
        level.nodes[loser_idx].text_similarity = sim_score
        level.nodes[loser_idx].idea_similarity = idea_sim

    # wb.save(file_path)
    # tree.dump("10NNofASpecificity.json")
    # print(f"Results written to {file_path}")

    # return col
