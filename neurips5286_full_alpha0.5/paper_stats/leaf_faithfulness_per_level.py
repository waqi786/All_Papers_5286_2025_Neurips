"""Leaf-to-node faithfulness / informativeness per level (3B judge, 2 sampled descendant papers per node), from the existing eval files. Run from the repo root."""
import json, math, statistics as st
def ms(xs):
    xs=[x for x in xs if isinstance(x,(int,float)) and not (isinstance(x,float) and math.isnan(x))]
    return (st.mean(xs), st.stdev(xs)/math.sqrt(len(xs)) if len(xs)>1 else 0.0) if xs else None
F={"COMPREHEND prompt (base map)":"results/eval_outputs/UF_random_prompts_all_base_blossom_eval.json",
   "Level-aware prompt":"results/experiments/level_aware/eval_outputs/UF_random_prompts_all_base_blossom_eval.json",
   "Centroid + level-aware":"results/experiments/centroid_la/eval_outputs/UF_random_prompts_all_base_blossom_eval.json"}
L=["# Leaf-to-node faithfulness and informativeness per level (mean ± SE over nodes)",""]
for name,p in F.items():
    e=json.load(open(p)); L+=[f"## {name}","","| Level | nodes | Faithfulness | Informativeness |","|---|---|---|---|"]
    for k in range(1,len(e["levels"])):
        ns=e["levels"][k]["nodes"]; f=ms(n.get("faithfulness1") for n in ns); i=ms(n.get("informativeness1") for n in ns)
        L.append(f"| {k} | {len(ns)} | {f[0]:.3f} ± {f[1]:.3f} | {i[0]:.3f} ± {i[1]:.3f} |")
    L.append("")
open("neurips5286_full_alpha0.5/paper_stats/leaf_faithfulness_per_level.md","w").write("\n".join(L))
