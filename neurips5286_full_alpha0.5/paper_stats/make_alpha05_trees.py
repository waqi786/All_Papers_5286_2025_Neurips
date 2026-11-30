"""Cut the leaf-aware tree (alpha=0.5) at the levels with K = 20, 41 and 165 groups and write 2-level trees
(leaves + the K group sentences), the same format the baselines were judged in (scripts/baselines.py trees)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); FD = os.path.dirname(HERE)
sys.path.insert(0, FD)
from tree_lib import Run   # same parent/child handling as every other experiment
OUT = os.path.join(HERE, "alpha05_judge"); os.makedirs(OUT, exist_ok=True)
run = Run(None, tree_path=os.path.join(FD, "runs", "full_a0.5", "results", "tree.json"), name="a05", cfg={})
L = run.levels
def leaves(i): return run.leaves(i)
leaf_level = {"level": 0, "nodes": [{"id": n["id"], "prompt": n["prompt"], "children": []} for n in L[0]["nodes"]]}
for K in (20, 41, 165):
    lv = min(range(1, len(L)), key=lambda k: abs(len(L[k]["nodes"]) - K))
    nodes = [{"id": n["id"], "prompt": (n.get("prompt") or n.get("summary") or "").strip(), "children": sorted(set(leaves(n["id"])))} for n in L[lv]["nodes"]]
    assert sum(len(n["children"]) for n in nodes) == len(L[0]["nodes"])
    p = os.path.join(OUT, f"alpha05_K{len(nodes)}_L{lv}.json")
    json.dump({"config": {"tree": "leaf-aware alpha=0.5", "level": lv}, "levels": [leaf_level, {"level": 1, "nodes": nodes}]}, open(p, "w"))
    print(p, len(nodes), "groups")
