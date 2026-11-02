"""
Common-summary generation (Qwen2.5-7B via vLLM).

For every matched pair (A, B) at a level, the 7B model writes ONE common "Abstract C"
that is supported by BOTH abstracts (the NeurIPS scientific-abstract prompt). That text
becomes the parent node at the next level.

Resumable: a pair that already has an accepted summary is skipped; a (re)generated
summary has its old scores cleared so it is evaluated again.
"""
from __future__ import annotations
import re
from concurrent.futures import ThreadPoolExecutor as _TPE

from openai import OpenAI          # OpenAI-compatible client, used ONLY for the local vLLM server
from tqdm import tqdm as _tqdm
from tree import Tree

_AUTO_NODE_TIMEOUT_S = 300         # 5 min hard limit per LLM call
_SUMMARY_CLIENT_CACHE = {}


def _summary_ok(n):
    s = n.summary
    return isinstance(s, str) and s.strip() != "" and not s.startswith("Error")


def _pair_done(n, threshold):
    """A pair is finished when it has a real summary that is either still waiting
    for evaluation or already passed the entail_2 threshold."""
    return _summary_ok(n) and (n.entail_2 is None or n.entail_2 > threshold)


def _reset_pair_eval(a, b):
    """A (re)generated summary must be evaluated again - clear the old scores,
    otherwise evaluate_common_summary() would skip it and keep the OLD summary's scores."""
    for n in (a, b):
        if n is None:
            continue
        n.evaluation = None
        n.evalScore = None
        n.entail_1 = None
        n.entail_2 = None
        n.faithfulness1 = n.faithfulness2 = None
        n.informativeness1 = n.informativeness2 = None
        n.evaluation_faithfulness = n.evaluation_informativeness = None


class _NodeTimeout(Exception):
    pass


def _get_summary_client(*, api_key, base_url, timeout=120.0, max_retries=3):
    """One cached client per local vLLM endpoint (a base_url is required)."""
    if not base_url:
        raise RuntimeError("A local vLLM base_url is required (see .env.example).")
    key = (api_key, base_url)
    if key not in _SUMMARY_CLIENT_CACHE:
        _SUMMARY_CLIENT_CACHE[key] = OpenAI(api_key=api_key, base_url=base_url,
                                            timeout=timeout, max_retries=max_retries)
    return _SUMMARY_CLIENT_CACHE[key]


def _call_with_timeout(fn, seconds=_AUTO_NODE_TIMEOUT_S):
    """Thread-safe timeout that never blocks on a stuck worker."""
    ex = _TPE(max_workers=1)
    fut = ex.submit(fn)
    try:
        return fut.result(timeout=seconds)
    except Exception as e:
        fut.cancel()
        if "Timeout" in type(e).__name__ or "timeout" in str(e).lower():
            raise _NodeTimeout(f"node exceeded {seconds}s")
        raise
    finally:
        ex.shutdown(wait=False)



# ---------------------------------------------------------------- level-aware prompt (experiment)
import os as _os_lvl
_PROMPT_MODE = _os_lvl.environ.get("SUMMARY_PROMPT", "neurips")      # "neurips" (default) or "level_aware"


def _level_guidance(level_idx: int) -> str:
    """Extra rules for the level-aware experiment. The two inputs are nodes of `level_idx`, so each
    already stands for about 2**level_idx papers. Levels 0-1 get no extra rules (same as the default)."""
    if level_idx < 2:
        return ""
    n = 2 ** level_idx
    if level_idx <= 4:
        scope = "the shared research problem or family of methods (a sub-field), in one or two sentences"
        detail = "Drop specific model names, datasets, numbers and results."
    elif level_idx <= 7:
        scope = "the broad research area that both groups belong to, in one or two sentences"
        detail = "Do not name specific techniques, models or datasets unless BOTH A and B are centrally about them."
    else:
        scope = "the most general research theme that both groups share, in ONE sentence of at most 25 words"
        detail = "Do not list techniques or methods as examples; describe the theme itself."
    return (f"Level guidance (this summary is a node at level {level_idx + 1} of a bottom-up topic tree):\n"
            f"- Abstract A and Abstract B each already summarize a group of about {n} papers.\n"
            f"- Abstract C must describe {scope}.\n"
            f"- {detail}\n"
            f"- Give A and B equal weight: Abstract C must fit both groups, not mainly one of them.\n\n")


def generate_summary(tree: Tree, level_idx: int, threshold=0, model_name="gemma", api_keys: dict = None):
    """Write the common summary of every matched pair at `level_idx`."""
    if model_name not in ("gemma", "gemma_eval"):
        raise RuntimeError("only the local vLLM models are allowed (gemma = Qwen2.5-7B, gemma_eval = Qwen2.5-3B)")
    endpoint = api_keys[model_name]
    client = _get_summary_client(api_key=endpoint["api_key"], base_url=endpoint["base_url"])
    level_obj = tree.levels[level_idx]
    summarized = set()

    for idx, node in _tqdm(list(enumerate(level_obj.nodes)), desc=f"L{level_idx} summaries (7B)", mininterval=60):
        if node.alive and _pair_done(node, threshold):
            continue  # resume: this pair already has an accepted summary
        if not node.alive:
            continue

        story1 = node.prompt
        story2 = (level_obj.nodes[node.match].prompt if node.match is not None else None)
        score = node.score
        partner_idx = node.match
        partner_node = level_obj.nodes[partner_idx] if partner_idx is not None else None

        print(f"Level {level_idx} │ Node {idx} │ Summary generation between prompts with entail_2 score: {node.entail_2}")

        if idx in summarized and node.entail_2 >= threshold:
            continue
        if not story1 or not story2:
            node.summary = "Error: One or both stories are missing. No summary generated."
            continue
        if not score:
            node.summary = "Error: Replicated row. No summary generated."
            continue

        prompt14 = f"""
You will be given two scientific abstracts (Abstract A and Abstract B). Your task is to generate a common Abstract C where Abstract C is implied by BOTH Abstract A and Abstract B. Every detail in Abstract C must be directly supported by BOTH Abstract A and Abstract B.

Rules:
- Abstract C must be a scientific summary sentence or paragraph, NOT a writing task, instruction, or request.
- The more similar Abstract A and B are, the longer Abstract C can be. The more different they are, the more general Abstract C should be.
- If A and B share no specific finding, method, or topic, write ONE concise sentence capturing their shared broader research area.
- NEVER invent facts, methods, numbers, datasets, or findings not present in both abstracts.
- Begin your Abstract C with "(start)" and end with "(end)."

Example 1 (Dissimilar subfields):
Abstract A: "This paper presents the first machine translation system for English-Pnar, achieving BLEU 14.97 Pnar-to-English."
Abstract B: "We propose a sentiment analysis model for Hausa using AfriBERTa, outperforming baselines on NaijaSenti."
Abstract C: (start) This work develops natural language processing systems for under-resourced languages. (end)

Example 2 (Moderately similar):
Abstract A: "We fine-tune mBERT for POS tagging on Kyrgyz, achieving 91% accuracy."
Abstract B: "We pretrain maiBERT for Maithili, achieving 87.02% on news classification."
Abstract C: (start) This work develops language-specific BERT models for under-resourced South and Central Asian languages and evaluates them on downstream NLP tasks. (end)

Example 3 (Very similar):
Abstract A: "We compare rule-based, MT, and LLM approaches for Zarma GEC, with M2M100 achieving 95.82% detection rate."
Abstract B: "We study GEC for Zarma using rule-based, MT, and LLM approaches, validating on Bambara."
Abstract C: (start) This work compares rule-based, machine translation, and large language model approaches for grammatical error correction in West African low-resource languages. (end)

Now carry out this task and output Abstract C for the following:

Abstract A: {story1}
Abstract B: {story2}

        """

        system_prompt = "You are a scientific editor who writes concise, faithful summaries that generalize two scientific abstracts A and B. Every claim must be supported by both abstracts."
        if _PROMPT_MODE == "level_aware":
            prompt14 = prompt14.replace("Now carry out this task", _level_guidance(level_idx) + "Now carry out this task", 1)

        try:
            response = _call_with_timeout(lambda: client.chat.completions.create(
                model=endpoint.get("model", "Qwen/Qwen2.5-7B-Instruct"),
                max_tokens=1024,
                stop=["<end_of_turn>"],   # never stop on "(end)": the extraction regex needs it
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt14},
                ],
            ))
        except _NodeTimeout as e:
            print(f"[TIMEOUT] {e}", flush=True)
            response = None
        except Exception as e:
            print(f"[LLM-ERROR] {type(e).__name__}: {e}", flush=True)
            response = None
        if response is None:
            print("[SKIP] LLM returned None - skipping node (it is retried on the next pass / resume)", flush=True)
            node.summary = "Error: LLM timeout/failure"
            continue
        raw = response.choices[0].message.content.strip()

        match = re.search(r"\(start\)(.*?)\(end\)", raw, re.I | re.S)
        summary = match.group(1).strip() if match else raw.strip()
        node.summary = summary
        if partner_node:
            partner_node.summary = summary
        summarized.add(idx)
        summarized.add(partner_idx)
        _reset_pair_eval(node, partner_node)


def get_entail_2_score(tree: Tree, level_idx: int):
    level = tree.levels[level_idx]
    checked = set()
    entail_2s = list()
    for node in level.nodes:
        if node.id not in checked and node.entail_2:
            entail_2s.append(node.entail_2)
            checked.add(node.id)
            checked.add(node.match)
    return entail_2s
