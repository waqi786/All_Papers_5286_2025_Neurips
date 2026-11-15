#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
# usage (from judge_validation/):  sbatch -J <name> --gres=gpu:<TP> --mem=<MEM> run_qwen.sh <hf_model> <name> <TP> <dtype>
set -u
JV="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$JV"
PY=/anvil/scratch/x-jhasan2/hawshiuan/waqar/COMPREHEND_public/comprehen_env_anvil/bin/python
MODEL="$1"; NAME="$2"; TP="$3"; DTYPE="$4"; PORT=$((8100 + RANDOM % 800))
export HF_HOME="$JV/hf_cache" HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
echo "[$(date)] node=$(hostname) model=$MODEL tp=$TP dtype=$DTYPE port=$PORT"; nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name "$NAME" --port "$PORT" \
    --tensor-parallel-size "$TP" --max-model-len 8192 --gpu-memory-utilization 0.90 --dtype "$DTYPE" \
    > "logs/vllm_${NAME}_${SLURM_JOB_ID}.log" 2>&1 &
SRV=$!
for i in $(seq 1 180); do curl -sf "http://localhost:$PORT/health" >/dev/null && break; kill -0 $SRV 2>/dev/null || { echo "vLLM died, see logs/vllm_${NAME}_${SLURM_JOB_ID}.log"; exit 1; }; sleep 10; done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "vLLM not ready after 30 min"; kill $SRV; exit 1; }
echo "[$(date)] vLLM ready"
$PY -I judge.py --judge "$NAME" --model "$NAME" --base-url "http://localhost:$PORT/v1" --workers 48; RC=$?
kill $SRV; wait $SRV 2>/dev/null
echo "[$(date)] done rc=$RC"; exit $RC
