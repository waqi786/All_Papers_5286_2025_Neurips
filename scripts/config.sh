# ---------------------------------------------------------------------------
# Settings for scripts/run_pipeline.sh, scripts/status.sh and scripts/setup_env.sh
#
# Defaults work for a fresh clone: a virtual environment in .venv and the
# Hugging Face model cache in .cache_hf (both inside the repository, both
# git-ignored). To use an existing environment / cache, put your own values in
# scripts/config.local.sh (git-ignored), e.g.
#     PYENV=/path/to/my/env
#     HF_CACHE=/path/to/huggingface/cache
# ---------------------------------------------------------------------------
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYENV="$REPO/.venv"               # Python environment with requirements.txt installed (venv or conda env)
HF_CACHE="$REPO/.cache_hf"        # model weights: Qwen2.5-7B (~15 GB), Qwen2.5-3B (~6 GB), all-mpnet-base-v2
MODULES=""                        # cluster modules to load first (e.g. "anaconda" or "cuda"), may be empty

SUMMARY_MODEL="Qwen/Qwen2.5-7B-Instruct"   # writes the common summaries   (vLLM, port 8000)
EVAL_MODEL="Qwen/Qwen2.5-3B-Instruct"      # does every evaluation          (vLLM, port 8001)
GPU_MEM_SUMMARY=0.50                        # GPU memory fractions (both models share one GPU)
GPU_MEM_EVAL=0.30
MAX_MODEL_LEN=8192
MAX_RESUBMITS=8                             # automatic SLURM resubmissions after a time-limit stop

# personal overrides (not in git)
[ -f "$REPO/scripts/config.local.sh" ] && . "$REPO/scripts/config.local.sh"
PY="$PYENV/bin/python"
