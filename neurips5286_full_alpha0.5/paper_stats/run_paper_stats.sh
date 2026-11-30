#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=paper_stats
#SBATCH --output=logs/%x_%j.log
# Sir's ToDo 8 and 1: (a) 3B judge (faithfulness / informativeness) on the leaf-aware tree (alpha=0.5) at K = 20, 41, 165;
# (b) standard errors for Table 1, appendix Table 4 and appendix Table 5.   Submit from this folder: sbatch run_paper_stats.sh
HERE="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$HERE" || exit 1
[ -f make_alpha05_trees.py ] || { echo "[ERROR] submit from neurips5286_full_alpha0.5/paper_stats"; exit 1; }
REPO="$(cd ../.. && pwd)"; . "$REPO/scripts/config.sh"
for m in $MODULES; do module load "$m"; done
unset PYTHONHOME; for C in "$REPO/leafaware_256/.venv" "$PYENV"; do "$C/bin/python" -c "import encodings, openai, sentence_transformers" 2>/dev/null && { PYENV="$C"; break; }; done; echo "[env] python: $PYENV/bin/python"
export PATH="$PYENV/bin:$PATH" HF_HOME="$HF_CACHE" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH="$REPO/src" TOKENIZERS_PARALLELISM=false
P3=$((8100 + (${SLURM_JOB_ID:-0} % 400))); export GEMMA_EVAL_BASE_URL="http://localhost:$P3/v1" GEMMA_EVAL_MODEL="$EVAL_MODEL"
mkdir -p logs alpha05_judge
PID=""; trap 'kill $PID 2>/dev/null' EXIT
set -e
echo "=== $(date '+%F %T') job $SLURM_JOB_ID: alpha=0.5 judge + standard errors ==="
python make_alpha05_trees.py
python -m vllm.entrypoints.openai.api_server --model "$EVAL_MODEL" --port $P3 --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.60 --dtype bfloat16 > logs/vllm_3b_paper_stats.log 2>&1 &
PID=$!
for i in {1..120}; do curl -s "http://localhost:$P3/v1/models" > /dev/null 2>&1 && { echo "3B judge READY"; break; }; sleep 5; done
curl -s "http://localhost:$P3/v1/models" > /dev/null || { echo "[ERROR] 3B judge did not start"; tail -20 logs/vllm_3b_paper_stats.log; exit 1; }
cd "$REPO"
for f in "$HERE"/alpha05_judge/alpha05_K*.json; do
    echo "=== $(date '+%F %T') judging $f ==="
    python src/evaluation/evaluate.py "$f" --model gemma_eval
done
cd "$HERE"; kill $PID 2>/dev/null || true
python standard_errors.py
echo "=== $(date '+%F %T') PAPER_STATS DONE ==="
