#!/bin/bash
# Progress of the follow-up experiments:  bash scripts/exp_status.sh
cd "$(dirname "$0")/.." || exit 1
. scripts/config.sh
[ -x "$PY" ] || PY=python3
echo "================ SLURM ================"
squeue -u "$USER" -o "%.10i %.14j %.9T %.11M %.12l %R" 2>/dev/null | grep -E "JOBID|level_aware|baselines|all_base" || echo "no jobs"
for tag in level_aware baselines; do
    LOG=$(ls -t logs/slurm_${tag}_*.log 2>/dev/null | head -1)
    echo; echo "================ $tag ================"
    [ -z "$LOG" ] && { echo "no log yet"; continue; }
    echo "log: $LOG"
    grep -h -E "READY|\[RESUME\]|\[SUMMARY\]|Level .* total|\[PROGRESS\]|\[SLURM\]|\[RESUBMIT\]|\[TREE\]|\[EVAL\]|\[DONE\]|=== |ERROR|Traceback" "$LOG" | tail -6
    echo "--- latest progress bar:"
    tail -c 30000 "${LOG%.log}.err" 2>/dev/null | tr '\r' '\n' | grep -E "it/s|s/it|%\|" | tail -1
    grep -c -E "Traceback|LLM-ERROR" "${LOG%.log}.err" 2>/dev/null | sed 's/^/errors in .err: /'
done
T=results/experiments/level_aware/UF_random_prompts_all_base_blossom.json
[ -f "$T" ] && "$PY" - "$T" << 'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); p = d["config"].get("progress", {})
print(f"\nlevel-aware tree: {len(d['levels'])} level(s) on disk {[len(l['nodes']) for l in d['levels']]} | progress {p}")
PYEOF
for f in results/experiments/level_aware/.tree_done results/experiments/level_aware/.eval_done results/experiments/baselines/.done; do
    [ -f "$f" ] && echo "DONE: $f"
done
