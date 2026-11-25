#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --job-name=full5286_metrics
#SBATCH --output=logs/full5286_metrics_%j.log
# All metrics on the full trees (old a=1 vs new a=0.5): review-score eta^2, k-means agreement, NMI, description
# metrics, Dasgupta cost, then the paper-intrusion test. Submitted automatically by run_full.sh.
FD=/anvil/scratch/x-jhasan2/hawshiuan/waqar/All_Papers_5286_2025_Neurips/neurips5286_full_alpha0.5; cd "$FD" || exit 1
SH="$FD/../leafaware_256"; PY="$SH/.venv/bin/python"
export HF_HOME="$SH/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
echo "=== $(date '+%F %T') job $SLURM_JOB_ID full metrics ==="
"$PY" full_metrics.py || exit 1
"$PY" full_intrusion.py || exit 1
echo "=== $(date '+%F %T') DONE ==="
