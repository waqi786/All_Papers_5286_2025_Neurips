#!/bin/bash
#SBATCH --account=cis261763-gpu
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=intrusion_desc_all
#SBATCH --output=logs/%x_%j.log
# ONE job for Prof. Chang's request: paper-intrusion test with text descriptions for k-means, balanced k-means,
# Ward and both trees, first on the 256-paper subsets (../leafaware_256) and then on the full 5,286 papers (here).
# Submit from neurips5286_full_alpha0.5/.
FD="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$FD" || exit 1
SH="${SHARED_DIR:-$FD/../leafaware_256}"; PY="${PY:-$SH/.venv/bin/python}"
export HF_HOME="${HF_CACHE_DIR:-$SH/hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 TOKENIZERS_PARALLELISM=false SKIP_CACHE_CHECK=1
echo "=== $(date '+%F %T') job $SLURM_JOB_ID intrusion test with descriptions (256 + full) ==="
nvidia-smi -L
RC=0
echo "--- part 1/2: 256-paper subsets ---"
if [ -s "$SH/analysis/intrusion_desc.md" ]; then echo "part 1 already done, skipped"; else ( cd "$SH" && "$PY" intrusion_desc.py ) || { echo "PART 1 FAILED"; RC=1; }; fi
echo "--- part 2/2: full 5,286 papers ---"
if [ -s "$FD/analysis/full_intrusion_desc.md" ]; then echo "part 2 already done, skipped"; else ( cd "$FD" && "$PY" full_intrusion_desc.py ) || { echo "PART 2 FAILED"; RC=1; }; fi
echo "=== $(date '+%F %T') FINISHED rc=$RC ==="
exit $RC
