#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=la_intrusion
#SBATCH --output=logs/%x_%j.log
# Paper-intrusion test with Qwen2.5-7B-Instruct (vLLM, offline) on the 256-paper trees and baselines.
set -u
LA="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$LA" || exit 1
export HF_HOME="$LA/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
echo "=== $(date '+%F %T') job $SLURM_JOB_ID intrusion test ==="
nvidia-smi -L
"$LA/.venv/bin/python" intrusion.py || exit 1
echo "=== $(date '+%F %T') DONE ==="
