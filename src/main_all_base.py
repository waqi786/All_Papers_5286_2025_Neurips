"""
Build the 5,286-paper NeurIPS tree (bottom-up, Blossom matching + LLM common summaries).

    python src/main_all_base.py            # build (or resume) the tree

Models (both served locally with vLLM, see .env.example and scripts/run_pipeline.sh):
    "gemma"      -> Qwen/Qwen2.5-7B-Instruct  (port 8000): common summaries + blossom main ideas
    "gemma_eval" -> Qwen/Qwen2.5-3B-Instruct  (port 8001): every evaluation (entailment, specificity,
                                                          faithfulness, informativeness)
("gemma" / "gemma_eval" are just the config names of the two local endpoints.)

Input : results/UF_random_prompts_all_base.json      (level 0 = the 5,286 papers)
Output: results/UF_random_prompts_all_base_blossom.json (the full tree, saved continuously)
        (or $TREE_OUT; experiments set it, together with SUMMARY_PROMPT and EMBED_CACHE_DIR)
The post-hoc evaluation is a separate step: src/evaluation/evaluate.py
"""
from pathlib import Path
import os
import os as _os2
import sys
import json as _json2
import threading as _as_thr
import time as _as_time
import time as _t2
import urllib.request as _url2


def _load_env(path: str = "") -> None:
    """Minimal .env loader (no dependency): KEY=VALUE lines, # comments.
    Resolves src/.env next to this file, so it works regardless of the cwd."""
    if not path:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        print(f"[INFO] no .env found at {path} -- using the defaults (localhost:8000 / localhost:8001)")
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


_load_env()
from common_summary_generation.summarize import generate_summary, get_entail_2_score
from evaluation.simple_eval import evaluate_common_summary, promote_to_next_level, propagate_attrs_up, record_stat, reassign
from tree import Tree
from retrieval.blossom_matching import get_nearest_neighbors_blossom
from retrieval.third_neighbor import find_third

# --------------------------------------------------------------------------- #
DATA_FILE = Path("results/UF_random_prompts_all_base.json")
MODEL_CONFIG = {
    "blossom": "gemma",              # Qwen2.5-7B: main-idea extraction for level-0 pairing
    "summary_generation": "gemma",   # Qwen2.5-7B: common summaries
    "evaluation": "gemma_eval",      # Qwen2.5-3B: all evaluation
}

def _assert_local_models_only():
    """Only the two local vLLM endpoints are allowed - no paid APIs."""
    for k, v in MODEL_CONFIG.items():
        if v not in ("gemma", "gemma_eval"):
            raise SystemExit(f"[BLOCKED] MODEL_CONFIG['{k}'] = '{v}'. Only the local vLLM models are allowed.")
    print("[SAFE] All model configs use local vLLM (gemma/gemma_eval)", flush=True)

_assert_local_models_only()

# Endpoints come from src/.env (see .env.example).
API_KEYS = {
    "gemma": {
        "api_key": os.environ.get("GEMMA_API_KEY", "DUMMY"),
        "base_url": os.environ.get("GEMMA_BASE_URL", "http://localhost:8000/v1"),
        # must match the vLLM server's model name (its --model, unless --served-model-name is set)
        "model": os.environ.get("GEMMA_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
    },
    "gemma_eval": {
        "api_key": os.environ.get("GEMMA_EVAL_API_KEY", "DUMMY"),
        "base_url": os.environ.get("GEMMA_EVAL_BASE_URL", "http://localhost:8001/v1"),
        "model": os.environ.get("GEMMA_EVAL_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
    },
}
# --------------------------------------------------------------------------- #


def _with_suffix(json_file: Path, suffix: str) -> Path:
    """<name>.json -> <name><suffix>.json (unchanged if already suffixed)."""
    if json_file.stem.endswith(suffix):
        return json_file
    return json_file.with_name(json_file.stem + suffix + ".json")


def _tree_config(method: str) -> dict:
    cfg = {"method": method,
           "summary_generation": MODEL_CONFIG["summary_generation"],
           "evaluation": MODEL_CONFIG["evaluation"]}
    if method == "blossom":
        cfg["blossom"] = MODEL_CONFIG["blossom"]
    return cfg


# --------------------------------------------------------------------------- #
#  Autosave every 15 minutes + vLLM health check
# --------------------------------------------------------------------------- #
_autosave_tree_ref = [None]
_autosave_file_ref = [None]
_autosave_stop = [_as_thr.Event()]

def _start_autosave_thread(tree, out_file, interval_min=15):
    """Save tree to out_file every `interval_min` minutes (background, separate process to avoid GIL)."""
    _autosave_tree_ref[0] = tree
    _autosave_file_ref[0] = out_file

    def _loop():
        import multiprocessing as _mp
        while not _autosave_stop[0].wait(interval_min * 60):
            try:
                t = _autosave_tree_ref[0]
                f = _autosave_file_ref[0]
                if t is None or f is None:
                    continue
                ts = _as_time.strftime('%H:%M:%S')
                print(f"[AUTO-SAVE-15M] Attempt at {ts}...", flush=True)
                # Dump in separate process so GIL/blocking does not stall main thread
                try:
                    tree_json = _json2.dumps(t.dump_dict()) if hasattr(t, 'dump_dict') else None
                except Exception:
                    tree_json = None
                if tree_json is None:
                    # fallback: direct dump with timing
                    _t0 = _as_time.time()
                    t.dump(str(f))
                    _dt = _as_time.time() - _t0
                else:
                    tmp = str(f) + '.tmp'
                    with open(tmp, 'w') as fh:
                        fh.write(tree_json)
                    import os as _os_av
                    _os_av.replace(tmp, str(f))
                    _dt = 0.0
                print(f"[AUTO-SAVE-15M] Saved to {f} at {_as_time.strftime('%H:%M:%S')} (took {_dt:.1f}s)", flush=True)
            except Exception as e:
                print(f"[AUTO-SAVE-15M] Failed: {type(e).__name__}: {e}", flush=True)

    th = _as_thr.Thread(target=_loop, daemon=True)
    th.start()
    print(f"[AUTO-SAVE-15M] Background thread started (every {interval_min} min)", flush=True)

# ═══════════════════════════════════════════════════════════════════



def _check_vllm_health():
    """Return True if at least one vLLM port is alive."""
    ports = [int(p) for p in _os2.environ.get("VLLM_HEALTH_PORTS", "8000,8001").split(",")]
    for port in ports:
        try:
            req = _url2.Request(f"http://localhost:{port}/v1/models", method="GET")
            with _url2.urlopen(req, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            continue
    return False


def build_hierarchy_tree(json_file: Path = DATA_FILE) -> None:
    """Runs the full hierarchy pipeline until one node remains - RESUMABLE.

    Progress lives in tree.config["progress"]. The tree is saved (atomically) after
    every stage, every 15 minutes (autosave thread) and on SIGUSR1, which SLURM sends
    15 minutes before the time limit. Re-running continues exactly where it stopped:
    finished levels are kept and finished pairs inside a level are skipped.
    Stages per level: start -> matched -> summarized -> specificity -> promoted -> done.
    Models: summaries + blossom main ideas = gemma (Qwen2.5-7B), evaluation = gemma_eval (Qwen2.5-3B).
    """
    import signal as _signal
    out_file = Path(os.environ["TREE_OUT"]) if os.environ.get("TREE_OUT") else _with_suffix(json_file, "_blossom")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    src = out_file if out_file.exists() else json_file
    tree = Tree.load(src)
    prog = dict((tree.config or {}).get("progress") or {})
    tree.config = _tree_config("blossom")
    tree.config["summary_prompt"] = os.environ.get("SUMMARY_PROMPT", "neurips")   # "neurips" or "level_aware"
    if not prog:
        prog = {"done_levels": 0, "level": 0, "stage": "start", "iter": 0, "post": False}
    tree.config["progress"] = prog
    lvl = prog["done_levels"]
    if src == out_file and out_file != json_file:
        print(f"[RESUME] {out_file}: {lvl} level(s) finished, level {prog['level']} at stage '{prog['stage']}'", flush=True)
    if prog.get("stage") not in ("promoted", "finished"):
        # anything built on top of the unfinished level is rebuilt from scratch
        if len(tree.levels) > lvl + 1:
            print(f"[RESUME] dropping {len(tree.levels) - lvl - 1} unfinished level(s) above level {lvl}", flush=True)
            tree.levels = tree.levels[:lvl + 1]
        for n in tree.levels[lvl].nodes:
            n.parent = []
        tree.next_id = max(n.id for l in tree.levels for n in l.nodes) + 1
    tree.dump(out_file)
    _start_autosave_thread(tree, out_file, interval_min=15)

    def _save(stage=None):
        if stage is not None:
            prog["stage"] = stage
        tree.dump(out_file)

    def _on_usr1(signum, frame):
        print("[SLURM] USR1 received (time limit near): saving tree and exiting for resubmit", flush=True)
        try:
            tree.dump(out_file)
            print(f"[SLURM] saved {out_file} (level {prog['level']}, stage '{prog['stage']}')", flush=True)
        finally:
            os._exit(99)
    _signal.signal(_signal.SIGUSR1, _on_usr1)

    threshold = 0.4
    level_idx = lvl
    while level_idx < len(tree.levels) and len(tree.levels[level_idx].nodes) > 1:
        # -- vLLM health check before each level --
        if not _check_vllm_health():
            print("[WARN] vLLM not responding - waiting 30s and retrying", flush=True)
            _t2.sleep(30)
            if not _check_vllm_health():
                print("[FATAL] vLLM still dead - saving progress and exiting", flush=True)
                _save()
                raise SystemExit(1)
        stage = prog["stage"] if prog.get("level") == level_idx else "start"
        if stage == "start":
            prog.update(level=level_idx, stage="start", iter=0)
        print(f"[HEALTH] vLLM OK, processing level {level_idx} ({len(tree.levels[level_idx].nodes)} nodes, stage '{stage}')", flush=True)

        if stage == "start":
            # find_third must run before blossom (it writes the embedding cache blossom reads)
            find_third(tree, level_idx)
            get_nearest_neighbors_blossom(tree, level_idx, custom_threshold=0.5,
                                          llm_model_name=MODEL_CONFIG["blossom"], api_keys=API_KEYS)
            prog["iter"] = 0
            _save("matched")
            stage = "matched"

        if stage == "matched":
            # pass 1 writes every summary; pass 2 rewrites (and re-evaluates) only pairs with entail_2 <= threshold
            entail_2s = [True]
            while prog["iter"] < 2 and any(entail_2s):
                print(f"[SUMMARY] level {level_idx} pass {prog['iter'] + 1}/2", flush=True)
                generate_summary(tree, level_idx, threshold, model_name=MODEL_CONFIG["summary_generation"], api_keys=API_KEYS)
                evaluate_common_summary(tree, level_idx, model_name=MODEL_CONFIG["evaluation"], api_keys=API_KEYS)
                print(tree.levels[level_idx].nodes[0].summary)
                print(tree.levels[level_idx].nodes[0].entail_2)
                entail_2s = [score <= threshold for score in get_entail_2_score(tree, level_idx)]
                prog["iter"] += 1
                _save()
            _save("summarized")
            stage = "summarized"

        if stage == "summarized":
            evaluate_common_summary(tree, level_idx, eval_specificity=True,
                                    model_name=MODEL_CONFIG["evaluation"], api_keys=API_KEYS)
            _save("specificity")
            stage = "specificity"

        if stage == "specificity":
            survivors = sum(1 for n in tree.levels[level_idx].nodes if n.alive)
            total = len(tree.levels[level_idx].nodes)
            print(f"Level {level_idx} │ total: {total} │ survivors: {survivors}", flush=True)
            record_stat(tree, level_idx)
            promote_to_next_level(tree, level_idx)
            _save("promoted")
            stage = "promoted"

        if stage == "promoted":
            reassign(tree, level_idx, 0.7, use_specificity_for_unmatched=True,
                     model_name=MODEL_CONFIG["evaluation"], api_keys=API_KEYS)
            prog.update(done_levels=level_idx + 1, level=level_idx + 1, stage="start", iter=0)
            _save()
        print(f"[PROGRESS] level {level_idx} done -> {prog['done_levels']} level(s) finished, "
              f"next level has {len(tree.levels[level_idx + 1].nodes) if level_idx + 1 < len(tree.levels) else 0} node(s)", flush=True)
        level_idx += 1

    if not prog.get("post"):
        _autosave_stop[0].set()                                    # no autosave while post-processing
        _signal.pthread_sigmask(_signal.SIG_BLOCK, {_signal.SIGUSR1})
        propagate_attrs_up(tree, attrs=["score", "evaluation", "entail_1", "entail_2"])
        # the official NeurIPS review scores are attached in the viewer step (visualisation/build_viewer.py)
        prog["post"] = True
        _save("finished")
        _signal.pthread_sigmask(_signal.SIG_UNBLOCK, {_signal.SIGUSR1})
    _autosave_stop[0].set()
    print(f"[DONE] tree complete: {len(tree.levels)} levels, root id {tree.levels[-1].nodes[0].id} -> {out_file}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] not in ("run",):
        sys.exit("usage: python src/main_all_base.py [run]")
    build_hierarchy_tree()
