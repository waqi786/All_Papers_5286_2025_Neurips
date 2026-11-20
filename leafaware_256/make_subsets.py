"""Random 256-paper subsets of the 5,286 NeurIPS papers (seeds 1, 2, 3).

    python make_subsets.py

For each seed writes subsets/s<seed>/:
  input.json                    level-0 tree input (ids 0..255, text = title + abstract, as in the main tree)
  paper_emb/paper_embeddings.npy  the main all-mpnet-base-v2 embeddings of these 256 papers (same rows)
  paper_emb/partitions.json     {"paper_ids": [0..255]}  (format the src code expects)
  orig_ids.json                 subset id -> id in the 5,286-paper tree
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
N_SUB = 256
lvl0 = json.load(open(os.path.join(ROOT, "results", "UF_random_prompts_all_base.json")))["levels"][0]["nodes"]
base = os.path.join(ROOT, "results", "experiments", "baselines")
ids = json.load(open(os.path.join(base, "partitions.json")))["paper_ids"]
E = np.load(os.path.join(base, "paper_embeddings.npy"))
row = {pid: i for i, pid in enumerate(ids)}
text = {n["id"]: n["prompt"] for n in lvl0}
assert len(text) == 5286 and E.shape == (5286, 768)
for seed in (1, 2, 3):
    pick = sorted(np.random.default_rng(seed).choice(sorted(text), N_SUB, replace=False).tolist())
    out = os.path.join(HERE, "subsets", f"s{seed}"); os.makedirs(os.path.join(out, "paper_emb"), exist_ok=True)
    nodes = [{"id": k, "prompt": text[o], "summary": None, "score": None, "match": None, "alive": True, "evaluation": None}
             for k, o in enumerate(pick)]
    json.dump({"levels": [{"level": 0, "nodes": nodes}]}, open(os.path.join(out, "input.json"), "w"), ensure_ascii=False)
    np.save(os.path.join(out, "paper_emb", "paper_embeddings.npy"), E[[row[o] for o in pick]])
    json.dump({"paper_ids": list(range(N_SUB))}, open(os.path.join(out, "paper_emb", "partitions.json"), "w"))
    json.dump(pick, open(os.path.join(out, "orig_ids.json"), "w"))
    print(f"seed {seed}: {N_SUB} papers -> {out}  (first ids {pick[:5]})")
