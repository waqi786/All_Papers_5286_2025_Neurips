"""Inputs for the full 5,286-paper tree with a = 0.5 (run inside neurips5286_full_alpha0.5/, called by run_full.sh).
  input.json            level 0 of the original full tree (same paper ids and texts)
  paper_emb/            all-mpnet-base-v2 paper embeddings + partitions.json (copied from ../results/experiments/baselines)
Reads ../results and ../results/experiments/baselines only; writes nothing outside this folder.
"""
import json, os, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
full = json.load(open(os.path.join(ROOT, "results", "UF_random_prompts_all_base_blossom.json")))
lvl0 = full["levels"][0]["nodes"]; assert len(lvl0) == 5286, len(lvl0)
nodes = [{"id": n["id"], "prompt": n["prompt"], "summary": None, "score": None, "match": None, "alive": True, "evaluation": None} for n in lvl0]
json.dump({"levels": [{"level": 0, "nodes": nodes}]}, open(os.path.join(HERE, "input.json"), "w"), ensure_ascii=False)
os.makedirs(os.path.join(HERE, "paper_emb"), exist_ok=True)
for f in ["paper_embeddings.npy", "partitions.json"]:
    shutil.copy(os.path.join(ROOT, "results", "experiments", "baselines", f), os.path.join(HERE, "paper_emb", f))
print(f"input.json: {len(nodes)} papers; original tree has {len(full['levels'])} levels ({', '.join(str(len(l['nodes'])) for l in full['levels'][:4])}, ...)")
