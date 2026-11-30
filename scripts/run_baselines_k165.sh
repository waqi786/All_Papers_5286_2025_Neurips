#!/bin/bash
#SBATCH --job-name=judge_k165
#SBATCH --partition=gpu
#SBATCH --account=cis261763-gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --output=logs/slurm_judge_k165_%j.log
#SBATCH --error=logs/slurm_judge_k165_%j.err
#
# Judge experiment at K = 165 (k-means / Ward + LLM summary, k-means + keywords), then the K = 165 table
# that also reads the three tree rows from the existing tree evaluations.  From the repository root:
#     sbatch scripts/run_baselines_k165.sh
# Resumable: re-submit after a stop and it continues.  Results: results/experiments/baselines_k165/
WORK="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$WORK" || exit 1
[ -f scripts/baselines_k165.py ] || { echo "[ERROR] submit from the repository root"; exit 1; }
. scripts/config.sh
for m in $MODULES; do module load "$m"; done
unset PYTHONHOME; for C in "$WORK/leafaware_256/.venv" "$PYENV"; do "$C/bin/python" -c "import encodings, openai, sentence_transformers" 2>/dev/null && { PYENV="$C"; break; }; done; echo "[env] python: $PYENV/bin/python"
export PATH="$PYENV/bin:$PATH" HF_HOME="$HF_CACHE" HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1 \
       PYTHONPATH="$WORK/src" TOKENIZERS_PARALLELISM=false
P7=$((8000 + (${SLURM_JOB_ID:-0} % 400) * 2)); P3=$((P7 + 1))
export GEMMA_BASE_URL="http://localhost:$P7/v1" GEMMA_EVAL_BASE_URL="http://localhost:$P3/v1"
D=results/experiments/baselines_k165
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
echo "=== $(date "+%F %T") job $SLURM_JOB_ID on $(hostname): judge K=165 ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/baselines_k165.py prepare
start_vllm "$SUMMARY_MODEL" $P7 "$GPU_MEM_SUMMARY" vllm_7b_k165.log
start_vllm "$EVAL_MODEL" $P3 "$GPU_MEM_EVAL" vllm_3b_k165.log
python scripts/baselines_k165.py summarize
python scripts/baselines_k165.py trees
for f in "$D"/*_llm.json "$D"/*_keywords.json; do
    echo "=== $(date "+%F %T") evaluating $f ==="
    python src/evaluation/evaluate.py "$f" --model gemma_eval
done
python scripts/baselines_k165.py table
touch "$D/.done"
echo "=== $(date "+%F %T") JUDGE K=165 DONE ==="
