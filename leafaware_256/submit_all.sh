#!/bin/bash
# Submits all runs. Baselines (ALPHA=1) first; every other run waits for its seed's baseline
# (afterok) and shares its levels 0-1, so differences come only from the new similarity.
#   seed 1: ALPHA = 1, 0.75, 0.5, 0.25, 0, adaptive
#   seeds 2, 3: ALPHA = 1, 0.5, adaptive
cd "$(dirname "$0")"; mkdir -p logs
sub() { sbatch --parsable -J "la_$1" --export=ALL,NAME=$1,SEED=$2,ALPHA=$3,FROM=$4 $5 run_tree.sh; }
for s in 1 2 3; do
    b=$(sub s${s}_a1 $s 1 "" ""); echo "seed $s baseline (ALPHA=1): job $b"
    if [ $s -eq 1 ]; then AL="0.75 0.5 0.25 0 adaptive"; else AL="0.5 adaptive"; fi
    for a in $AL; do
        j=$(sub s${s}_a$a $s $a s${s}_a1 "--dependency=afterok:$b"); echo "seed $s ALPHA=$a: job $j (after $b)"
    done
done
