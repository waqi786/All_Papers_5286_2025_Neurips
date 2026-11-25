#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --signal=B:USR1@900
#SBATCH --job-name=full5286_a05
#SBATCH --output=logs/full5286_a05_%j.log
#SBATCH --error=logs/full5286_a05_%j.err
#
# Full 5,286-paper tree with the leaf-aware similarity, a = 0.5 (Prof. Chang's default), built exactly like the
# original tree (../scripts/run_pipeline.sh): the tree is saved after every stage, every 15 minutes (autosave in
# src/main_all_base.py) and when SLURM warns 15 min before the 48 h limit (USR1); the job then resubmits itself
# and continues where it stopped. Levels 0-1 are shared with the original tree
# (../results/UF_random_prompts_all_base_blossom.json, read only). When the tree and its evaluation are done,
# run_full_metrics.sh is submitted automatically. Submit from this folder:  sbatch run_full.sh
FD="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$FD" || exit 1
SH="${SHARED_DIR:-$FD/../leafaware_256}"; PY="${PY:-$SH/.venv/bin/python}"; SELF="$FD/run_full.sh"   # override SHARED_DIR / PY if needed
NAME=full_a0.5; ALPHA=0.5; RUN="$FD/runs/$NAME"; MAX_RESUBMITS=8
TREE_OUT="$RUN/results/tree.json"; TREE_DONE="$RUN/results/.tree_done"; EVAL_DONE="$RUN/results/.eval_done"; COUNTER="$RUN/results/.resubmits"
mkdir -p "$RUN/results" "$RUN/outputs" "$RUN/logs" "$FD/logs"
[ -d "$FD/src" ] || cp -r "$SH/src" "$FD/src"                       # same patched code as leafaware_256
{ [ -f "$FD/input.json" ] && [ -f "$FD/paper_emb/paper_embeddings.npy" ]; } || "$PY" "$FD/prepare_full.py" || exit 1
export HF_HOME="${HF_CACHE_DIR:-$SH/hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$FD/src" ALPHA="$ALPHA" PAPER_EMB_DIR="$FD/paper_emb" TREE_OUT EMBED_CACHE_DIR="$RUN/outputs" SUMMARY_PROMPT=neurips
P7=$((8000 + (${SLURM_JOB_ID:-0} % 400) * 2)); P3=$((P7 + 1))
export GEMMA_BASE_URL="http://localhost:$P7/v1" GEMMA_EVAL_BASE_URL="http://localhost:$P3/v1" VLLM_HEALTH_PORTS="$P7,$P3"

PID_7B=""; PID_3B=""; PYPID=""
trap 'kill $PID_7B $PID_3B 2>/dev/null' EXIT
trap 'echo "[SLURM] $(date "+%F %T") time limit in 15 min -> asking python to save"; [ -n "$PYPID" ] && kill -USR1 $PYPID 2>/dev/null' USR1
resubmit() {
    n=$(cat "$COUNTER" 2>/dev/null || echo 0); n=$((n + 1))
    if [ "$n" -gt "$MAX_RESUBMITS" ]; then echo "[RESUBMIT] limit of $MAX_RESUBMITS reached ($1) - NOT resubmitting"; exit 1; fi
    echo "$n" > "$COUNTER"; echo "[RESUBMIT] #$n/$MAX_RESUBMITS ($1): $(sbatch --chdir="$FD" "$SELF")"; exit 0
}
run_py() { "$@" & PYPID=$!; local rc; while :; do wait $PYPID; rc=$?; kill -0 $PYPID 2>/dev/null || break; done; PYPID=""; return $rc; }
after_py() {
    if [ "$2" -eq 99 ]; then resubmit "$1 saved before the time limit"; fi
    if [ "$3" -lt 1800 ]; then echo "[ERROR] $1 failed after only $3 s (exit $2) - looks like a real bug, NOT resubmitting"; exit 1; fi
    resubmit "$1 stopped with exit code $2"
}
start_vllm() {
    "$PY" -m vllm.entrypoints.openai.api_server --model "$1" --port "$2" --max-model-len 8192 \
        --gpu-memory-utilization "$3" --dtype bfloat16 > "$RUN/logs/$4" 2>&1 &
    local pid=$!
    for i in {1..180}; do curl -s "http://localhost:$2/v1/models" > /dev/null 2>&1 && { echo "$1 READY on port $2"; echo $pid > "$RUN/logs/.pid_$2"; return 0; }; sleep 5; done
    echo "[ERROR] $1 did not start"; tail -20 "$RUN/logs/$4"; resubmit "$1 failed to start"
}

if [ -f "$TREE_DONE" ] && [ -f "$EVAL_DONE" ]; then echo "Tree and evaluation already finished."; exit 0; fi
echo "=== $(date "+%F %T") job $SLURM_JOB_ID | $NAME ALPHA=$ALPHA | resubmits so far: $(cat "$COUNTER" 2>/dev/null || echo 0) ==="
nvidia-smi -L
printf '{"name":"%s","alpha":"%s","from":"../results/UF_random_prompts_all_base_blossom.json"}\n' "$NAME" "$ALPHA" > "$RUN/config.json"
cd "$RUN"
cp -n "$FD/input.json" results/UF_random_prompts_all_base.json
[ -f "$TREE_OUT" ] || "$PY" "$FD/seed_from.py" "$FD/../results/UF_random_prompts_all_base_blossom.json" "$TREE_OUT" || exit 1

start_vllm Qwen/Qwen2.5-7B-Instruct $P7 0.50 vllm_7b.log; PID_7B=$(cat "$RUN/logs/.pid_$P7")
start_vllm Qwen/Qwen2.5-3B-Instruct $P3 0.30 vllm_3b.log; PID_3B=$(cat "$RUN/logs/.pid_$P3")
if [ ! -f "$TREE_DONE" ]; then
    echo "=== $(date "+%F %T") TREE (resumable) ==="
    T0=$SECONDS; run_py "$PY" "$FD/src/main_all_base.py" run; rc=$?
    echo "[TREE] exit code $rc after $((SECONDS - T0)) s"
    [ $rc -eq 0 ] && touch "$TREE_DONE" || after_py "tree" $rc $((SECONDS - T0))
fi
echo "=== $(date "+%F %T") POST-HOC EVALUATION (resumable) ==="
T0=$SECONDS; run_py "$PY" "$FD/src/evaluation/evaluate.py" "$TREE_OUT" --model gemma_eval; rc=$?
echo "[EVAL] exit code $rc after $((SECONDS - T0)) s"
[ $rc -eq 0 ] || after_py "evaluation" $rc $((SECONDS - T0))
touch "$EVAL_DONE"; rm -f "$COUNTER"
echo "=== $(date "+%F %T") TREE + EVALUATION DONE -> submitting metrics: $(cd "$FD" && sbatch "$FD/run_full_metrics.sh") ==="
