#!/bin/bash
#SBATCH --job-name=baselines
#SBATCH --partition=gpu
#SBATCH --account=cis261763-gpu
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --output=logs/slurm_baselines_%j.log
#SBATCH --error=logs/slurm_baselines_%j.err
#
# Step 3 - k-means / Ward baselines with the same evaluation as the tree.  From the repository root:
#     sbatch scripts/run_baselines.sh
# Every step is resumable (re-submit after a stop and it continues).
WORK="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$WORK" || exit 1
[ -f scripts/baselines.py ] || { echo "[ERROR] submit from the repository root"; exit 1; }
. scripts/config.sh
for m in $MODULES; do module load "$m"; done
export PATH="$PYENV/bin:$PATH" HF_HOME="$HF_CACHE" VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src"
P7=$((8000 + (${SLURM_JOB_ID:-0} % 400) * 2)); P3=$((P7 + 1))
export GEMMA_BASE_URL="http://localhost:$P7/v1" GEMMA_EVAL_BASE_URL="http://localhost:$P3/v1"
D=results/experiments/baselines
mkdir -p logs "$D"
PIDS=""
trap 'kill $PIDS 2>/dev/null' EXIT
start_vllm() { # model port mem log
    python -m vllm.entrypoints.openai.api_server --model "$1" --port "$2" --max-model-len "$MAX_MODEL_LEN" \
        --gpu-memory-utilization "$3" --dtype bfloat16 > "logs/$4" 2>&1 &
    PIDS="$PIDS $!"
    for i in {1..120}; do curl -s "http://localhost:$2/v1/models" > /dev/null 2>&1 && { echo "$1 READY on port $2"; return 0; }; sleep 5; done
    echo "[ERROR] $1 did not start"; tail -20 "logs/$4"; exit 1
}
set -e
echo "=== $(date "+%F %T") job $SLURM_JOB_ID: baselines ==="
python scripts/baselines.py prepare
start_vllm "$SUMMARY_MODEL" $P7 "$GPU_MEM_SUMMARY" vllm_7b_baselines.log
start_vllm "$EVAL_MODEL" $P3 "$GPU_MEM_EVAL" vllm_3b_baselines.log
python scripts/baselines.py summarize
python scripts/baselines.py trees
for f in "$D"/*_llm.json "$D"/*_keywords.json; do
    echo "=== $(date "+%F %T") evaluating $f ==="
    python src/evaluation/evaluate.py "$f" --model gemma_eval
done
touch "$D/.done"
python scripts/experiments_report.py
echo "=== $(date "+%F %T") BASELINES DONE ==="
