#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --job-name=beat_nav
#SBATCH --output=logs/%x_%j.log
# Experiment B: navigation test on the existing trees and Ward
# Submit from neurips5286_full_alpha0.5/beat_baselines/ :   sbatch run_nav.sh
# Resumable: generated texts are cached in results/, so a resubmission continues.
FD="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$FD" || exit 1
[ -f nav_test.py ] || { echo "[ERROR] submit from neurips5286_full_alpha0.5/beat_baselines"; exit 1; }
SH="$FD/../../leafaware_256"; PY="${PY:-$SH/.venv/bin/python}"
export HF_HOME="${HF_CACHE_DIR:-$SH/hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 TOKENIZERS_PARALLELISM=false
mkdir -p logs results
echo "=== $(date '+%F %T') job $SLURM_JOB_ID: Experiment B: navigation test on the existing trees and Ward ==="
nvidia-smi -L
"$PY" nav_test.py; RC=$?
echo "=== $(date '+%F %T') FINISHED rc=$RC ==="
exit $RC
