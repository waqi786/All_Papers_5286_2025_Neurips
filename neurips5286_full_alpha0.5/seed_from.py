"""Start a tree from a finished baseline tree, sharing levels 0 and 1 (same paper pairs and level-1 texts),
so the two trees differ only where the new similarity acts (matching from level 1 upward).
Same logic as ../scripts/seed_experiment.py with --keep 1.

    python seed_from.py <baseline_tree.json> <out_tree.json>
"""
import json, os, sys
src, out = sys.argv[1], sys.argv[2]; keep = 1
if os.path.exists(out):
    sys.exit(f"{out} exists - resuming it")
data = json.load(open(src)); levels = data["levels"]
assert len(levels) > keep + 1, "baseline tree is not finished"
root = levels[-1]["nodes"][0]
RESET_NONE = ["match", "score", "score2", "mainIdea", "summary", "text_similarity", "idea_similarity", "evaluation",
              "evalScore", "entail_1", "entail_2", "third", "third_score", "evaluation_specificity", "specificity",
              "faithfulness1", "faithfulness2", "informativeness1", "informativeness2", "evaluation_faithfulness",
              "evaluation_informativeness", "specificity_faithfulness", "specificity_informativeness",
              "evaluation_specificity_faithfulness", "evaluation_specificity_informativeness"]
data["levels"] = levels[:keep + 1]
PROPAGATED = ["score", "evaluation", "entail_1", "entail_2", "faithfulness1", "faithfulness2", "informativeness1", "informativeness2"]
by_id = {n["id"]: n for l in data["levels"] for n in l["nodes"]}
for k in range(keep):
    for child in data["levels"][k]["nodes"]:
        for pid in child.get("parent") or []:
            if pid in by_id:
                for attr in PROPAGATED:
                    if attr in by_id[pid]:
                        child[attr] = by_id[pid][attr]
for n in data["levels"][keep]["nodes"]:
    for k, v in root.items():
        if k not in ("id", "prompt", "children"):
            n[k] = v
    for k in RESET_NONE:
        if k in n:
            n[k] = None
    n["parent"] = []; n["alive"] = True
    if "unmatched" in n: n["unmatched"] = False
    if "summary_blocked" in n: n["summary_blocked"] = False
cfg = data.get("config") or {}
cfg["progress"] = {"done_levels": keep, "level": keep, "stage": "start", "iter": 0, "post": False}
cfg["seeded_from"] = {"tree": src, "shared_levels": list(range(keep + 1))}
data["config"] = cfg
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(data, open(out + ".tmp", "w"), ensure_ascii=False); os.replace(out + ".tmp", out)
print(f"seeded {out} from {src}: levels 0-{keep} shared ({', '.join(str(len(l['nodes'])) for l in data['levels'])} nodes)")
