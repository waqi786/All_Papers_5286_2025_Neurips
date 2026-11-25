"""
Top-K nearest-neighbor graph builder for blossom matching.

Replaces the dense O(N^2) graph (all pairs) with a sparse graph
where each node connects only to its K most similar neighbors.

This drastically reduces edges (e.g. 14M -> ~80K for N=5286, K=30)
and makes blossom max_weight_matching finish much faster.

Config via environment variable BLOSSOM_TOP_K (default 30).
Set BLOSSOM_TOP_K=0 to fall back to dense graph.
"""
from __future__ import annotations
import os
import numpy as np
import networkx as nx


def get_top_k(default: int = 30) -> int:
    """Read TOP_K from environment; 0 or negative means dense."""
    try:
        return int(os.environ.get("BLOSSOM_TOP_K", str(default)))
    except ValueError:
        return default


def build_topk_graph(similarity_matrix: np.ndarray, top_k: int = None) -> nx.Graph:
    """
    Build a graph where each node connects to its top_k most similar nodes.

    Args:
        similarity_matrix: N x N symmetric similarity (cosine) matrix.
        top_k: number of nearest neighbors per node. If None/<=0, returns
               a DENSE graph (all pairs) — same as original behavior.

    Returns:
        networkx.Graph with weighted edges.
    """
    if top_k is None:
        top_k = get_top_k()

    N = similarity_matrix.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(N))

    # Dense fallback
    if top_k <= 0 or top_k >= N - 1:
        print(f"[TOPK] Dense mode (top_k={top_k}, N={N})", flush=True)
        for i in range(N):
            row = similarity_matrix[i]
            for j in range(i + 1, N):
                G.add_edge(i, j, weight=float(row[j]))
        print(f"[TOPK] Dense graph built: nodes={G.number_of_nodes():,} edges={G.number_of_edges():,}", flush=True)
        return G

    # Top-K mode
    print(f"[TOPK] Top-K mode (K={top_k}, N={N})", flush=True)
    kk = min(top_k + 1, N)
    _next_report = max(100, N // 10)

    for i in range(N):
        row = similarity_matrix[i]
        # argpartition gives top-K indices (unsorted) — faster than full sort
        topk = np.argpartition(-row, kk - 1)[:kk]
        for j in topk:
            j = int(j)
            if j == i:
                continue
            if i < j:   # add each undirected edge only once
                G.add_edge(i, j, weight=float(row[j]))

        if i >= _next_report:
            print(f"[TOPK] Building: {i}/{N} nodes, edges={G.number_of_edges():,}", flush=True)
            _next_report += max(100, N // 10)

    print(
        f"[TOPK] Top-K graph built: nodes={G.number_of_nodes():,} "
        f"edges={G.number_of_edges():,} "
        f"(dense would be {N*(N-1)//2:,})",
        flush=True,
    )
    return G
