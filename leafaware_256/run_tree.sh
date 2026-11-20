#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.log
#
# Build + evaluate ONE 256-paper tree. Submitted by submit_all.sh with:
#   NAME   run name, e.g. s1_a1.00        SEED  subset seed (1, 2, 3)
#   ALPHA  1 (original), 0.75, 0.5, 0.25, 0, or "adaptive"
#   FROM   (optional) baseline run whose levels 0-1 are shared
# Everything is written to runs/$NAME/ inside this folder.
set -u
LA="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$LA" || exit 1
RUN="$LA/runs/$NAME"; mkdir -p "$RUN/results" "$RUN/outputs" "$RUN/logs"
PY="$LA/.venv/bin/python"
export HF_HOME="$LA/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$LA/src" ALPHA="$ALPHA" PAPER_EMB_DIR="$LA/subsets/s$SEED/paper_emb"
export TREE_OUT="$RUN/results/tree.json" EMBED_CACHE_DIR="$RUN/outputs" SUMMARY_PROMPT=neurips
P7=$((8000 + (SLURM_JOB_ID % 400) * 2)); P3=$((P7 + 1))
export GEMMA_BASE_URL="http://localhost:$P7/v1" GEMMA_EVAL_BASE_URL="http://localhost:$P3/v1" VLLM_HEALTH_PORTS="$P7,$P3"
echo "=== $(date '+%F %T') job $SLURM_JOB_ID | NAME=$NAME SEED=$SEED ALPHA=$ALPHA FROM=${FROM:-none} ==="
nvidia-smi -L
printf '{"name":"%s","seed":%s,"alpha":"%s","from":"%s","job":"%s"}\n' "$NAME" "$SEED" "$ALPHA" "${FROM:-}" "$SLURM_JOB_ID" > "$RUN/config.json"

cd "$RUN"
cp -n "$LA/subsets/s$SEED/input.json" results/UF_random_prompts_all_base.json
if [ -n "${FROM:-}" ] && [ ! -f "$TREE_OUT" ]; then
    "$PY" "$LA/seed_from.py" "$LA/runs/$FROM/results/tree.json" "$TREE_OUT" || exit 1
fi

PIDS=""
trap 'kill $PIDS 2>/dev/null' EXIT
start_vllm() {  # model port mem log
    "$PY" -m vllm.entrypoints.openai.api_server --model "$1" --port "$2" --max-model-len 8192 \
        --gpu-memory-utilization "$3" --dtype bfloat16 > "logs/$4" 2>&1 &
    PIDS="$PIDS $!"
    for i in $(seq 1 180); do curl -s "http://localhost:$2/v1/models" >/dev/null 2>&1 && { echo "$1 READY on $2"; return 0; }; sleep 5; done
    echo "[ERROR] $1 did not start"; tail -30 "logs/$4"; exit 1
}
start_vllm Qwen/Qwen2.5-7B-Instruct $P7 0.50 vllm_7b.log
start_vllm Qwen/Qwen2.5-3B-Instruct $P3 0.30 vllm_3b.log

if [ ! -f results/.tree_done ]; then
    echo "=== $(date '+%F %T') TREE ==="
    "$PY" "$LA/src/main_all_base.py" run || { echo "[ERROR] tree failed"; exit 1; }
    touch results/.tree_done
fi
if [ ! -f results/.eval_done ]; then
    echo "=== $(date '+%F %T') POST-HOC EVALUATION ==="
    "$PY" "$LA/src/evaluation/evaluate.py" "$TREE_OUT" --model gemma_eval || { echo "[ERROR] evaluation failed"; exit 1; }
    touch results/.eval_done
fi
echo "=== $(date '+%F %T') DONE $NAME ==="
