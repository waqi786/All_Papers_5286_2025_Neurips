#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu-debug
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --job-name=la_basedesc
#SBATCH --output=logs/%x_%j.log
# Prof. Chang's metric for k-means, balanced k-means, Ward and both trees on the 256-paper subsets.
# Every cluster is described by Qwen2.5-7B-Instruct from its 20 most central papers (cached, so a rerun resumes).
set -u
LA="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$LA" || exit 1
export HF_HOME="$LA/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
echo "=== $(date '+%F %T') job $SLURM_JOB_ID baseline description metric (256) ==="
nvidia-smi -L
"$LA/.venv/bin/python" baseline_desc_metric.py || exit 1
echo "=== $(date '+%F %T') DONE ==="
