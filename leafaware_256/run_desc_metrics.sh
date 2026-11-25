#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu-debug
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=la_desc
#SBATCH --output=logs/%x_%j.log
# Description-aware metrics (Prof. Chang's metric + checks) and Dasgupta cost on the 256-paper trees.
set -u
LA="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$LA" || exit 1
export HF_HOME="$LA/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
echo "=== $(date '+%F %T') job $SLURM_JOB_ID description metrics ==="
"$LA/.venv/bin/python" description_metrics.py || exit 1
echo "=== $(date '+%F %T') DONE ==="
