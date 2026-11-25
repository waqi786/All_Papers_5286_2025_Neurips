#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=full5286_basedesc
#SBATCH --output=logs/%x_%j.log
# Prof. Chang's metric for k-means, balanced k-means, Ward and both trees on the full 5,286-paper corpus (L3-L10).
# Every cluster is described by Qwen2.5-7B-Instruct from its 20 most central papers (cached, so a rerun resumes).
FD="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$FD" || exit 1          # submit from this folder
SH="${SHARED_DIR:-$FD/../leafaware_256}"; PY="${PY:-$SH/.venv/bin/python}"
export HF_HOME="${HF_CACHE_DIR:-$SH/hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
echo "=== $(date '+%F %T') job $SLURM_JOB_ID baseline description metric (full) ==="
nvidia-smi -L
"$PY" full_baseline_desc_metric.py || exit 1
echo "=== $(date '+%F %T') DONE ==="
