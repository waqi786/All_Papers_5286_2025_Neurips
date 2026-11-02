"""
Build the level-0 input of the tree from the NeurIPS data:

    python scripts/make_input.py            # -> results/UF_random_prompts_all_base.json

Every paper with at least 3 reviews (5,286 papers) becomes one leaf whose text is
"<title>. <abstract>". The papers are shuffled with a fixed seed (42), so the file is
exactly reproducible.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "neurips_all.csv")
OUT = os.path.join(ROOT, "results", "UF_random_prompts_all_base.json")

np.random.seed(42)
df = pd.read_csv(SRC)
df = df[df["num_reviews"] >= 3].reset_index(drop=True)
print(f"Loaded {len(df)} papers with >= 3 reviews")

order = np.random.permutation(len(df))
nodes = []
for new_id, i in enumerate(order):
    row = df.iloc[i]
    nodes.append({"id": new_id, "prompt": f"{row['title']}. {row['abstract']}",
                  "summary": None, "score": None, "match": None, "alive": True, "evaluation": None})
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump({"levels": [{"level": 0, "nodes": nodes}]}, f, ensure_ascii=False)
print(f"written {OUT} ({len(nodes)} papers, {os.path.getsize(OUT) / 1e6:.1f} MB)")
