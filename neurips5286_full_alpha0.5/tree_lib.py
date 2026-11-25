"""Shared helpers for the 256-paper analyses: tree reading and balanced k-means (same logic as analyze.py)."""
from collections import defaultdict
import json, os
import numpy as np

class Run:  # identical tree reading to analyze.py / compare_kmeans.py
    def __init__(self, d, tree_path=None, name=None, cfg=None):
        """d = run folder with config.json and results/tree.json, or pass tree_path (+ name, cfg) directly."""
        self.name = name or os.path.basename(d)
        self.cfg = cfg if cfg is not None else json.load(open(os.path.join(d, "config.json")))
        t = json.load(open(tree_path or os.path.join(d, "results", "tree.json"))); self.levels = t["levels"]; self.L = len(self.levels) - 1
        self.level_of = {n["id"]: k for k, l in enumerate(self.levels) for n in l["nodes"]}
        self.node = {n["id"]: n for l in self.levels for n in l["nodes"]}
        self.kids = defaultdict(list)
        for k in range(self.L):
            nxt = {n["id"] for n in self.levels[k + 1]["nodes"]}; listed = defaultdict(list)
            for n in self.levels[k + 1]["nodes"]:
                for c in n.get("children") or []: listed[c].append(n["id"])
            for n in self.levels[k]["nodes"]:
                par = [p for p in (n.get("parent") or []) if p in nxt] or listed.get(n["id"], [])
                if par: self.kids[par[0]].append(n["id"])
        self.leaf_ids = [n["id"] for n in self.levels[0]["nodes"]]; self.pos = {p: i for i, p in enumerate(self.leaf_ids)}
    def leaves(self, i):
        out, stack = [], [i]
        while stack:
            j = stack.pop(); ch = self.kids.get(j, []) if self.level_of[j] > 0 else []
            if ch: stack.extend(ch)
            else: out.append(j)
        return out
    def labels(self, k):
        lab = np.full(len(self.pos), -1)
        for c, n in enumerate(self.levels[k]["nodes"]):
            for l in self.leaves(n["id"]): lab[self.pos[l]] = c
        assert (lab >= 0).all(); return lab
    def descriptions(self, k):
        return [(n.get("prompt") or n.get("summary") or "").strip() for n in self.levels[k]["nodes"]]

def balanced_from(X, km, sizes, iters=10):  # identical to analyze.py
    C = km.cluster_centers_.copy(); K = len(C); N = len(X); cap0 = np.array(sorted(sizes, reverse=True)); lab = None
    for _ in range(iters):
        D = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
        want = np.bincount(D.argmin(1), minlength=K); cap = np.empty(K, int); cap[np.argsort(-want)] = cap0
        left = cap.copy(); new = np.full(N, -1); done = 0
        for flat in np.argsort(D, axis=None):
            i, c = divmod(flat, K)
            if new[i] < 0 and left[c] > 0:
                new[i] = c; left[c] -= 1; done += 1
                if done == N: break
        if lab is not None and (new == lab).all(): break
        lab = new
        for c in range(K): C[c] = X[lab == c].mean(0)
    return lab

