#!/bin/bash
#SBATCH --job-name=all_base
#SBATCH --partition=gpu
#SBATCH --account=cis261763-gpu
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/slurm_all_base_%j.log
#SBATCH --error=logs/slurm_all_base_%j.err
#
# 5,286-paper NeurIPS tree: build + evaluate, fully resumable.  Submit FROM THE REPO ROOT:
#     sbatch scripts/run_pipeline.sh
# (change --partition / --account above for your cluster; one ~40 GB GPU is enough)
#
#   Qwen2.5-7B (vLLM, port 8000) -> common summaries (+ blossom main ideas)
#   Qwen2.5-3B (vLLM, port 8001) -> every evaluation (in-tree + post-hoc)
# The tree is saved after every stage, every 15 min, and when SLURM warns 15 min before the
# time limit (USR1). The job then resubmits itself and continues exactly where it stopped.
# Progress bars (tqdm) are in logs/slurm_all_base_<jobid>.err;  health check: bash scripts/status.sh
#
# Experiment mode (same pipeline, separate output folder):
#     EXP=level_aware sbatch -J level_aware -o logs/slurm_level_aware_%j.log -e logs/slurm_level_aware_%j.err \
#         --export=ALL,EXP=level_aware scripts/run_pipeline.sh
#   -> results/experiments/level_aware/  (tree, evaluation, viewer); the summary prompt mode = $EXP

WORK="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$WORK" || exit 1
[ -f src/main_all_base.py ] || { echo "[ERROR] run sbatch from the repository root (src/main_all_base.py not found in $WORK)"; exit 1; }
. scripts/config.sh
SELF="$WORK/scripts/run_pipeline.sh"
TREE=results/UF_random_prompts_all_base_blossom.json
TREE_DONE=results/.all_base_tree_done
EVAL_DONE=results/.all_base_eval_done
COUNTER=results/.all_base_resubmits
EXP=${EXP:-}
SB_EXTRA=()
if [ -n "$EXP" ]; then
    EXPDIR=results/experiments/$EXP
    TREE=$EXPDIR/UF_random_prompts_all_base_blossom.json
    TREE_DONE=$EXPDIR/.tree_done; EVAL_DONE=$EXPDIR/.eval_done; COUNTER=$EXPDIR/.resubmits
    mkdir -p "$EXPDIR"
    export TREE_OUT="$TREE" EMBED_CACHE_DIR="outputs/$EXP" SUMMARY_PROMPT="${PROMPT_MODE:-$EXP}"
    SB_EXTRA=(-J "$EXP" -o "logs/slurm_${EXP}_%j.log" -e "logs/slurm_${EXP}_%j.err" --export="ALL,EXP=$EXP")
fi
# one port pair per job, so two jobs on the same node never collide
P7=$((8000 + (${SLURM_JOB_ID:-0} % 400) * 2)); P3=$((P7 + 1))
export GEMMA_BASE_URL="http://localhost:$P7/v1" GEMMA_EVAL_BASE_URL="http://localhost:$P3/v1" VLLM_HEALTH_PORTS="$P7,$P3"
TAG=${EXP:-all_base}

for m in $MODULES; do module load "$m"; done
[ -x "$PY" ] || { echo "[ERROR] no Python environment at $PYENV - run: bash scripts/setup_env.sh"; exit 1; }
export PATH="$PYENV/bin:$PATH" HF_HOME="$HF_CACHE" VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1 PYTHONPATH="$WORK/src"
mkdir -p results/eval_outputs outputs logs "$HF_CACHE"

PID_7B=""; PID_3B=""; PYPID=""
trap 'kill $PID_7B $PID_3B 2>/dev/null' EXIT
trap 'echo "[SLURM] $(date "+%F %T") time limit in 15 min -> asking python to save"; [ -n "$PYPID" ] && kill -USR1 $PYPID 2>/dev/null' USR1

resubmit() {   # $1 = reason
    n=$(cat "$COUNTER" 2>/dev/null || echo 0); n=$((n + 1))
    if [ "$n" -gt "$MAX_RESUBMITS" ]; then
        echo "[RESUBMIT] limit of $MAX_RESUBMITS reached ($1) - NOT resubmitting, check the logs"; exit 1
    fi
    echo "$n" > "$COUNTER"
    echo "[RESUBMIT] #$n/$MAX_RESUBMITS ($1): $(sbatch --chdir="$WORK" "${SB_EXTRA[@]}" "$SELF")"
    exit 0
}
run_py() {     # python runs in the background so the USR1 trap can fire while it works
    "$@" & PYPID=$!
    local rc
    while :; do wait $PYPID; rc=$?; kill -0 $PYPID 2>/dev/null || break; done
    PYPID=""; return $rc
}
after_py() {   # $1 = step name, $2 = exit code, $3 = seconds the step ran
    if [ "$2" -eq 99 ]; then resubmit "$1 saved before the time limit"; fi
    if [ "$3" -lt 1800 ]; then
        echo "[ERROR] $1 failed after only $3 s (exit $2) - looks like a real bug, NOT resubmitting"; exit 1
    fi
    resubmit "$1 stopped with exit code $2"
}
start_vllm() { # $1 = model, $2 = port, $3 = GPU memory fraction, $4 = log name
    python -m vllm.entrypoints.openai.api_server --model "$1" --port "$2" \
        --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$3" --dtype bfloat16 > "logs/$4" 2>&1 &
    local pid=$!
    for i in {1..120}; do curl -s "http://localhost:$2/v1/models" > /dev/null 2>&1 && { echo "$1 READY on port $2"; echo $pid > "logs/.pid_$2"; return 0; }; sleep 5; done
    echo "[ERROR] $1 did not start"; tail -20 "logs/$4"; resubmit "$1 failed to start"
}

if [ -f "$TREE_DONE" ] && [ -f "$EVAL_DONE" ]; then echo "Tree and evaluation already finished."; exit 0; fi
echo "=== $(date "+%F %T") job $SLURM_JOB_ID | resubmits so far: $(cat "$COUNTER" 2>/dev/null || echo 0) ==="
nvidia-smi -L

echo "=== $TAG: vLLM $SUMMARY_MODEL (summaries, port $P7) ==="
start_vllm "$SUMMARY_MODEL" $P7 "$GPU_MEM_SUMMARY" "vllm_7b_$TAG.log"; PID_7B=$(cat logs/.pid_$P7)
echo "=== $TAG: vLLM $EVAL_MODEL (evaluation, port $P3) ==="
start_vllm "$EVAL_MODEL" $P3 "$GPU_MEM_EVAL" "vllm_3b_$TAG.log"; PID_3B=$(cat logs/.pid_$P3)

if [ ! -f "$TREE_DONE" ]; then
    echo "=== $(date "+%F %T") TREE (resumable) ==="
    T0=$SECONDS; run_py python src/main_all_base.py run; rc=$?
    echo "[TREE] exit code $rc after $((SECONDS - T0)) s"
    [ $rc -eq 0 ] && touch "$TREE_DONE" || after_py "tree" $rc $((SECONDS - T0))
fi

echo "=== $(date "+%F %T") POST-HOC EVALUATION with $EVAL_MODEL (resumable) ==="
T0=$SECONDS; run_py python src/evaluation/evaluate.py "$TREE" --model gemma_eval; rc=$?
echo "[EVAL] exit code $rc after $((SECONDS - T0)) s"
[ $rc -eq 0 ] || after_py "evaluation" $rc $((SECONDS - T0))
touch "$EVAL_DONE"; rm -f "$COUNTER"

echo "=== $(date "+%F %T") VIEWER + FIGURES ==="
if [ -n "$EXP" ]; then
    python visualisation/build_viewer.py --tree "$TREE" --eval "$EXPDIR/eval_outputs/$(basename "$TREE" .json)_eval.json" \
        --out "$EXPDIR/viewer_$EXP.html"
    python scripts/experiments_report.py
else
    python visualisation/build_viewer.py && python scripts/make_figures.py && python scripts/make_diagrams.py
fi
echo "=== $(date "+%F %T") ALL DONE ($TAG) ==="
