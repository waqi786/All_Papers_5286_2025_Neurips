"""
Start an experiment tree from the finished main tree, sharing its lower levels.

    python scripts/seed_experiment.py level_aware --keep 2

copies results/UF_random_prompts_all_base_blossom.json to
results/experiments/<name>/UF_random_prompts_all_base_blossom.json, keeps levels 0..keep
(levels below `keep` are finished; the nodes of level `keep` are reset to fresh, unmatched
nodes) and marks the progress so the pipeline continues at level `keep`, stage "start".
With --keep 2 both trees share the papers, the level-1 pairs and the level-2 nodes, and
differ only where the level-aware prompt starts to act.
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--keep", type=int, default=2)
ap.add_argument("--src", default="results/UF_random_prompts_all_base_blossom.json")
a = ap.parse_args()

out_dir = os.path.join("results", "experiments", a.name)
out = os.path.join(out_dir, "UF_random_prompts_all_base_blossom.json")
if os.path.exists(out):
    raise SystemExit(f"{out} already exists - not overwriting (delete it to start the experiment again)")
data = json.load(open(a.src))
levels = data["levels"]
assert len(levels) > a.keep + 1, "the source tree is not finished"
root = levels[-1]["nodes"][0]
RESET_NONE = ["match", "score", "score2", "mainIdea", "summary", "text_similarity", "idea_similarity", "evaluation",
              "evalScore", "entail_1", "entail_2", "third", "third_score", "evaluation_specificity", "specificity",
              "faithfulness1", "faithfulness2", "informativeness1", "informativeness2", "evaluation_faithfulness",
              "evaluation_informativeness", "specificity_faithfulness", "specificity_informativeness",
              "evaluation_specificity_faithfulness", "evaluation_specificity_informativeness"]
data["levels"] = levels[:a.keep + 1]
# The finished tree stores each pair's scores on the parent it created (propagate_attrs_up). Move them back
# onto the children, as during a build, so the experiment's own post-processing propagates them correctly.
PROPAGATED = ["score", "evaluation", "entail_1", "entail_2", "faithfulness1", "faithfulness2", "informativeness1", "informativeness2"]
by_id = {n["id"]: n for l in data["levels"] for n in l["nodes"]}
for k in range(a.keep):
    for child in data["levels"][k]["nodes"]:
        for pid in child.get("parent") or []:
            if pid in by_id:
                for attr in PROPAGATED:
                    if attr in by_id[pid]:
                        child[attr] = by_id[pid][attr]
for n in data["levels"][a.keep]["nodes"]:
    for k, v in root.items():                       # same fields as a freshly promoted node
        if k not in ("id", "prompt", "children"):
            n[k] = v
    for k in RESET_NONE:
        if k in n:
            n[k] = None
    n["parent"] = []
    n["alive"] = True
    if "unmatched" in n:
        n["unmatched"] = False
    if "summary_blocked" in n:
        n["summary_blocked"] = False
cfg = data.get("config") or {}
cfg["progress"] = {"done_levels": a.keep, "level": a.keep, "stage": "start", "iter": 0, "post": False}
cfg["seeded_from"] = {"tree": a.src, "shared_levels": list(range(a.keep + 1))}
data["config"] = cfg
os.makedirs(out_dir, exist_ok=True)
tmp = out + ".tmp"
json.dump(data, open(tmp, "w"), ensure_ascii=False)
os.replace(tmp, out)
print(f"seeded {out}: levels 0-{a.keep} shared with the main tree "
      f"({', '.join(str(len(l['nodes'])) for l in data['levels'])} nodes); the run continues at level {a.keep}")
