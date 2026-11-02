#!/bin/bash
# One-time setup for a fresh clone:  bash scripts/setup_env.sh
#   1) creates the Python environment ($PYENV from scripts/config.sh, default .venv)
#   2) installs requirements.txt (vLLM, PyTorch, sentence-transformers, faiss, ...)
#   3) downloads the three models into $HF_CACHE (default .cache_hf) so GPU jobs never wait on downloads
# Needs Python 3.10-3.12 and internet access (run it on a login node).
set -e
cd "$(dirname "$0")/.."
. scripts/config.sh
for m in $MODULES; do module load "$m"; done

if [ ! -x "$PY" ]; then
    PYTHON_BIN=${PYTHON_BIN:-$(command -v python3.11 || command -v python3)}
    echo "=== creating virtual environment $PYENV with $($PYTHON_BIN --version) ==="
    "$PYTHON_BIN" -m venv "$PYENV"
fi
echo "=== installing requirements.txt into $PYENV ==="
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements.txt

echo "=== downloading models into $HF_CACHE ==="
mkdir -p "$HF_CACHE"
HF_HOME="$HF_CACHE" "$PY" - << PYEOF
from huggingface_hub import snapshot_download
for repo in ["$SUMMARY_MODEL", "$EVAL_MODEL", "sentence-transformers/all-mpnet-base-v2"]:
    print("downloading", repo, flush=True)
    snapshot_download(repo)
print("all models cached")
PYEOF
mkdir -p logs outputs results/eval_outputs
[ -f src/.env ] || cp .env.example src/.env
echo "=== done. Next: sbatch scripts/run_pipeline.sh   (from this folder) ==="
