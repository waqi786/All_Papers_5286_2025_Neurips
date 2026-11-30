#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=05:00:00
#SBATCH --job-name=beat_hybrid
#SBATCH --output=logs/%x_%j.log
# Experiment A: Hybrid ROOTS upper levels (Ward-Blossom and top-down) + intrusion + navigation
# Submit from neurips5286_full_alpha0.5/beat_baselines/ :   sbatch run_hybrid.sh
# Resumable: generated texts are cached in results/, so a resubmission continues.
FD="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$FD" || exit 1
[ -f hybrid_tree.py ] || { echo "[ERROR] submit from neurips5286_full_alpha0.5/beat_baselines"; exit 1; }
SH="$FD/../../leafaware_256"; PY="${PY:-$SH/.venv/bin/python}"
export HF_HOME="${HF_CACHE_DIR:-$SH/hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 TOKENIZERS_PARALLELISM=false
mkdir -p logs results
echo "=== $(date '+%F %T') job $SLURM_JOB_ID: Experiment A: Hybrid ROOTS upper levels (Ward-Blossom and top-down) + intrusion + navigation ==="
nvidia-smi -L
"$PY" hybrid_tree.py; RC=$?
echo "=== $(date '+%F %T') FINISHED rc=$RC ==="
exit $RC
