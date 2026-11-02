#!/bin/bash
# Health check for the 5286 tree job (scripts/run_pipeline.sh):  bash scripts/status.sh
# Shows: job state, which level/stage is running, progress + ETA, errors, last activity,
# what the GPU node is doing, and the average summary length per finished level.
cd "$(dirname "$0")/.." || exit 1
. scripts/config.sh
[ -x "$PY" ] || PY=python3
TREE=results/UF_random_prompts_all_base_blossom.json
EVAL=results/eval_outputs/UF_random_prompts_all_base_blossom_eval.json
now=$(date +%s)

echo "================ 1) SLURM JOB ================"
JOB=$(squeue -u "$USER" -n all_base -h -o "%i %T %M %N %R" 2>/dev/null | head -1)
if [ -z "$JOB" ]; then echo "no all_base job in the queue"; else
  set -- $JOB; ID=$1; STATE=$2; TIME=$3; NODE=$4
  echo "job $ID  state=$STATE  running for $TIME  node=$NODE"
  [ "$STATE" = "PENDING" ] && echo "-> waiting for a GPU. Nothing to check yet (reason: $5)."
fi
[ -f results/.all_base_resubmits ] && echo "resubmits so far: $(cat results/.all_base_resubmits)"
[ -f results/.all_base_tree_done ] && echo "TREE FINISHED"
[ -f results/.all_base_eval_done ] && echo "EVALUATION FINISHED - everything is done"

LOG=$(ls -t logs/slurm_all_base_*.log 2>/dev/null | head -1); ERR=${LOG%.log}.err
[ -z "$LOG" ] && { echo "no log yet"; exit 0; }
echo; echo "================ 2) WHAT IT IS DOING ($LOG) ================"
grep -h -E "READY|\[RESUME\]|\[HEALTH\]|\[SUMMARY\]|\[PHASE\]|Level .* total|\[PROGRESS\]|\[SLURM\]|\[RESUBMIT\]|\[TREE\]|\[EVAL\]|\[DONE\]|ALL BASE|=== .*(TREE|EVALUATION)" "$LOG" | tail -8
echo "--- progress bar (tqdm):"
tail -c 20000 "$ERR" 2>/dev/null | tr '\r' '\n' | grep -E "summaries \(7B\)|eval \(3B\)|specificity \(3B\)|post-hoc eval" | tail -1

echo; echo "================ 3) IS IT ALIVE? ================"
last=$(stat -c %Y "$LOG" "$ERR" 2>/dev/null | sort -n | tail -1); idle=$(( (now - last) / 60 ))
echo "last log activity: $idle min ago"
lastline=$(grep -v -E "^\s*$" "$LOG" | tail -1 | cut -c1-120)
echo "last log line   : $lastline"
if [ -f results/.all_base_eval_done ]; then echo "VERDICT: DONE - tree and evaluation finished"
elif [ -n "$STATE" ] && [ "$STATE" = "RUNNING" ]; then
  if echo "$lastline" | grep -q -E "blossom max_weight_matching|Computing similarity|Building similarity|Loading SentenceTransformer|Encoding"; then
    echo "VERDICT: OK - in a quiet CPU step (embeddings / blossom matching). Can be silent for up to ~1-2 h at level 0."
  elif [ $idle -lt 15 ]; then echo "VERDICT: OK - running normally"
  elif [ $idle -lt 40 ]; then echo "VERDICT: WARNING - quiet for $idle min. Check again in 15 min (section 5 shows if python is busy)."
  else echo "VERDICT: PROBLEM? - no activity for $idle min. Send this whole output."; fi
fi
[ -f "$TREE" ] && echo "tree saved: $(( (now - $(stat -c %Y $TREE)) / 60 )) min ago (saves every stage + every 15 min)"

echo; echo "================ 4) ERRORS / RETRIES ================"
printf "Traceback: %s | LLM-ERROR: %s | TIMEOUT: %s | JUDGE-RETRY: %s | summary 'Error:' lines: %s\n" \
  "$(grep -c Traceback "$LOG" "$ERR" 2>/dev/null | awk -F: '{s+=$2} END {print s+0}')" "$(grep -c LLM-ERROR "$LOG")" \
  "$(grep -c TIMEOUT "$LOG")" "$(grep -c JUDGE-RETRY "$LOG")" "$(grep -c '^Error:' "$LOG")"
grep -h -A3 Traceback "$LOG" "$ERR" 2>/dev/null | tail -8
for f in logs/vllm_7b_all_base.log logs/vllm_3b_all_base.log; do
  [ -f $f ] && grep -i -E "out of memory|CUDA error|Traceback" $f | tail -2 | sed "s#^#$f: #"
done
echo "(a few LLM-ERROR/TIMEOUT/JUDGE-RETRY are normal - they are retried; Traceback or vLLM 'out of memory' are not)"

if [ -n "$NODE" ] && [ "$STATE" = "RUNNING" ]; then
  echo; echo "================ 5) ON THE GPU NODE ($NODE) ================"
  timeout 20 ssh -o ConnectTimeout=5 -o BatchMode=yes "$NODE" \
    "ps -u $USER -o pid,etime,%cpu,%mem,cmd | grep -E 'main_all_base|evaluate.py|vllm' | grep -v grep | cut -c1-140; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader" 2>/dev/null \
    || echo "(could not ssh to the node - skip this section)"
fi

echo; echo "================ 6) QUALITY CHECK: are summaries getting more abstract? ================"
[ -f "$TREE" ] && "$PY" - "$TREE" << 'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); L = d["levels"]; prog = (d.get("config") or {}).get("progress", {})
print(f"progress: {prog.get('done_levels', 0)} level(s) finished | now: level {prog.get('level')} stage '{prog.get('stage')}' pass {prog.get('iter')}")
print("level | nodes | summaries written | errors | avg words of parent text | entail_2 avg")
for k, l in enumerate(L):
    ns = l["nodes"]; pairs = [n for n in ns if n.get("alive") and n.get("match") is not None]
    ok = [n for n in pairs if n.get("summary") and not str(n["summary"]).startswith("Error")]
    err = [n for n in pairs if str(n.get("summary") or "").startswith("Error")]
    w = [len(str(n.get("prompt") or "").split()) for n in ns]
    e2 = [n["entail_2"] for n in pairs if isinstance(n.get("entail_2"), (int, float))]
    print(f"{k:5d} | {len(ns):5d} | {len(ok):5d}/{len(pairs):<5d} | {len(err):6d} | {sum(w)/len(w):24.1f} | {(sum(e2)/len(e2)) if e2 else float('nan'):.2f}")
last = [n for l in L for n in l["nodes"] if n.get("summary") and not str(n["summary"]).startswith("Error")]
if last:
    print("latest summary written:", str(last[-1]["summary"])[:300])
PYEOF
[ -f "$EVAL" ] && echo "post-hoc evaluation file: $EVAL ($(du -h $EVAL | cut -f1))"
echo; echo "Tip: level 0 is by far the slowest (5,286 papers). Higher levels halve in size each time."
