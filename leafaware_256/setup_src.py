"""Copy the repository's src/ into this folder and add the leaf-aware similarity (Prof. Chang's request).
Nothing outside this folder is changed.

    python setup_src.py

Change (only in ./src/retrieval/blossom_matching.py, the copy):
  from level 1 upward ("second layer"), the matching similarity between nodes A and B becomes
      sim(A,B) = a * cos(E_text_A, E_text_B) + (1 - a) * cos(mean(E_leaves_A), mean(E_leaves_B))
  a = $ALPHA (default 1 = the original method). ALPHA=adaptive uses a = max(0, 1 - level/8).
"""
import os, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
SRC, DST = os.path.join(HERE, "..", "src"), os.path.join(HERE, "src")
if os.path.exists(DST):
    shutil.rmtree(DST)
shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns("__pycache__", ".env"))
f = os.path.join(DST, "retrieval", "blossom_matching.py")
s = open(f).read()
anchor = "    similarity_matrix = np.matmul(corpus_embeddings, corpus_embeddings.T)  # cosine similarity since normalized\n"
assert s.count(anchor) == 1, "anchor not found - src changed?"
add = anchor + '''
    # ---- leaf-aware similarity (leafaware_256 experiment) ----
    _alpha_env = os.environ.get("ALPHA", "1")
    if not level_is_zero and _alpha_env not in ("1", "1.0"):
        _a = max(0.0, 1.0 - level_idx / 8.0) if _alpha_env == "adaptive" else float(_alpha_env)
        _leaf = _centroid_embeddings(tree, level, active_idxs)
        assert _leaf.shape[0] == similarity_matrix.shape[0], (_leaf.shape, similarity_matrix.shape)
        similarity_matrix = _a * similarity_matrix + (1.0 - _a) * np.matmul(_leaf, _leaf.T)
        print(f"[LEAF-AWARE] level {level_idx}: sim = {_a:.3f} * cos(text) + {1 - _a:.3f} * cos(mean leaf emb), "
              f"{similarity_matrix.shape[0]} nodes", flush=True)
'''
s = s.replace(anchor, add)
open(f, "w").write(s)
print("src copied to", DST, "and leaf-aware similarity added to retrieval/blossom_matching.py")
