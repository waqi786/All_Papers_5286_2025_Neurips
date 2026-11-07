"""
Step 5b - which tree-building choices match the NeurIPS primary areas best?  (CPU only, no LLM)

    python scripts/structure_variants.py            # resumable; ~30-60 min on one CPU

The real tree matches nodes above level 0 by the embedding of their LLM summary, and Blossom pairs
every node at every level. This script rebuilds only the STRUCTURE of the tree with Blossom
(max-weight matching on a top-30 similarity graph, as in the pipeline) under different choices,
and scores every hierarchy against the NeurIPS primary areas with the same metrics as step 5:
  paper_centroid          node = mean embedding of its papers, every node paired
  paper_centroid_drop25   same, but the weakest 25 % of each level's pairs stay unmatched (promoted alone)
  paper_centroid_drop50   same with 50 %
References: the real trees (summary embeddings), Ward, k-means, random.
Flat scores are taken by cutting each hierarchy top-down to K clusters (undoing the latest merges first).
Writes results/experiments/structure/  (cached matchings + report.json).
"""
import json, os, random, sys, time
from collections import defaultdict

import numpy as np
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
OUT = P("results", "experiments", "structure")
os.makedirs(OUT, exist_ok=True)
B = P("results", "experiments", "baselines")
TOPK = 30
VARIANTS = {"paper_centroid": 0.0, "paper_centroid_drop25": 0.25, "paper_centroid_drop50": 0.5}

parts = json.load(open(os.path.join(B, "partitions.json")))
X = np.load(os.path.join(B, "paper_embeddings.npy"))
pids = parts["paper_ids"]
Ks = sorted(int(k) for k in parts["tree_levels"])
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def blossom(E):
    """max-weight matching on the top-k cosine graph of the rows of E (as in the pipeline)"""
    n = len(E)
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    k = min(TOPK, n - 1)
    nb = np.argpartition(-S, k - 1, axis=1)[:, :k]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in nb[i]:
            G.add_edge(i, int(j), weight=float(S[i, j]))
    M = nx.max_weight_matching(G, maxcardinality=True)
    return sorted(((min(a, b), max(a, b), float(S[a, b])) for a, b in M), key=lambda t: -t[2])


def build(drop, init=None):
    """returns merges [(new_id, [child ids], level)], leaves are paper positions 0..n-1.
    init = (merges of the shared lower levels, their top level): continue from those clusters."""
    n = len(X)
    members = {i: [i] for i in range(n)}
    active = list(range(n))
    merges, nxt, level = [], n, 0
    if init:
        merges, level = [tuple(m) for m in init[0]], init[1]
        for node, ch, _ in merges:
            members[node] = [x for c in ch for x in members[c]]
        used_ = {c for _, ch, _ in merges for c in ch}
        active = [c for c in list(range(n)) + [m[0] for m in merges] if c not in used_]
        nxt = max([m[0] for m in merges] + [n - 1]) + 1
    cache0 = os.path.join(OUT, "level0_pairs.json")
    while len(active) > 1:
        E = np.vstack([X[members[c]].mean(axis=0) for c in active])
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        t = time.time()
        if level == 0 and not init and os.path.exists(cache0):
            pairs = [tuple(p) for p in json.load(open(cache0))]
        else:
            pairs = blossom(E)
            if level == 0 and not init:
                json.dump(pairs, open(cache0, "w"))
        keep = max(1, int(round(len(pairs) * (1 - drop))))
        pairs = pairs[:keep]                                   # strongest pairs first
        used = set()
        new_active = []
        for a, b, _ in pairs:
            ca, cb = active[a], active[b]
            members[nxt] = members[ca] + members[cb]
            merges.append((nxt, [ca, cb], level + 1))
            new_active.append(nxt); used.update((a, b)); nxt += 1
        new_active += [c for i, c in enumerate(active) if i not in used]
        log(f"  level {level}: {len(active)} -> {len(new_active)} nodes ({len(pairs)} pairs, {time.time() - t:.0f}s)")
        active, level = new_active, level + 1
    return merges


# ---------------------------------------------------------------- scoring
meta = json.load(open(P("data", "openreview_meta.json")))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import pandas as pd
df = pd.read_csv(P("data", "neurips_all.csv"))
df = df[df["num_reviews"] >= 3].reset_index(drop=True)
np.random.seed(42)
order = np.random.permutation(len(df))
id2pid = {new_id: str(df.iloc[i]["paper_id"]).strip() for new_id, i in enumerate(order)}
area = [meta[id2pid[p]]["primary_area"] for p in pids]          # per paper position
classes = sorted(set(area)); cidx = {c: j for j, c in enumerate(classes)}
y = np.array([cidx[a] for a in area])
C = len(classes)
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def dendrogram_purity(merges, n):
    cnt = {i: np.eye(C)[y[i]] for i in range(n)}
    num = 0.0
    for node, ch, _ in merges:
        vecs = [cnt[c] for c in ch]
        tot = np.sum(vecs, axis=0); size = tot.sum()
        pairs = (tot ** 2 - np.sum([v ** 2 for v in vecs], axis=0)) / 2
        num += float((pairs * tot / size).sum()); cnt[node] = tot
    yc = np.bincount(y, minlength=C)
    return num / float((yc * (yc - 1) / 2).sum())


def cut(merges, n, K):
    """undo the latest merges until there are >= K clusters; return a label per paper position"""
    kids = {node: ch for node, ch, _ in merges}
    roots = set(kids) | set(range(n))
    for _, ch, _ in merges:
        roots -= set(ch)
    clusters = sorted(roots, reverse=True)                      # higher id = created later
    while len(clusters) < K:
        top = max((c for c in clusters if c in kids), default=None)
        if top is None:
            break
        clusters.remove(top); clusters += kids[top]
    lab = np.empty(n, int)
    for j, c in enumerate(clusters):
        stack = [c]
        while stack:
            u = stack.pop()
            if u in kids:
                stack += kids[u]
            else:
                lab[u] = j
    return lab


def score(merges, n, name):
    row = {"method": name, "dendrogram_purity": round(dendrogram_purity(merges, n), 4),
           "levels": max(l for _, _, l in merges)}
    for K in Ks:
        lab = cut(merges, n, K)
        sizes = np.bincount(lab)
        row[f"K{K}"] = {"clusters": int(len(sizes)), "nmi": round(float(normalized_mutual_info_score(y, lab)), 4),
                        "ari": round(float(adjusted_rand_score(y, lab)), 4),
                        "purity": round(float(sum(np.bincount(y[lab == c]).max() for c in range(len(sizes))) / n), 4),
                        "largest": round(float(sizes.max() / n), 3)}
    return row


def tree_merges(path):
    """merges of a real tree, in paper positions (one parent per node, as in the report)"""
    levels = json.load(open(path))["levels"]
    pos = {p: i for i, p in enumerate(pids)}
    L = len(levels) - 1
    kids = defaultdict(list)
    for k in range(L):
        nxt = {nd["id"] for nd in levels[k + 1]["nodes"]}
        listed = defaultdict(list)
        for nd in levels[k + 1]["nodes"]:
            for c in nd.get("children") or []:
                listed[c].append(nd["id"])
        for nd in levels[k]["nodes"]:
            par = [q for q in (nd.get("parent") or []) if q in nxt] or listed.get(nd["id"], [])
            if par:
                kids[par[0]].append(nd["id"])
    remap, out, nxt_id = {}, [], len(pids)
    for p in pids:
        remap[p] = pos[p]
    for k in range(1, L + 1):
        for nd in levels[k]["nodes"]:
            ch = [remap[c] for c in kids.get(nd["id"], []) if c in remap]
            if not ch:
                continue
            if len(ch) == 1:
                remap[nd["id"]] = ch[0]; continue
            remap[nd["id"]] = nxt_id; out.append((nxt_id, ch, k)); nxt_id += 1
    return out


n = len(pids)
rows = []
for name, path in [("tree (main, summary embeddings)", P("results", "UF_random_prompts_all_base_blossom.json")),
                   ("tree (level-aware, summary embeddings)", P("results", "experiments", "level_aware", "UF_random_prompts_all_base_blossom.json"))]:
    if os.path.exists(path):
        rows.append(score(tree_merges(path), n, name)); log("scored", name)
from scipy.cluster.hierarchy import linkage
Z = linkage(X, method="ward")
rows.append(score([(n + t, [int(Z[t, 0]), int(Z[t, 1])], t + 1) for t in range(len(Z))], n, "Ward")); log("scored Ward")
for name, drop in VARIANTS.items():
    f = os.path.join(OUT, name + ".json")
    if os.path.exists(f):
        merges = [tuple(m) for m in json.load(open(f))]
    else:
        log(f"building {name} (drop {drop:.0%} weakest pairs per level)")
        merges = build(drop)
        json.dump(merges, open(f, "w"))
    rows.append(score(merges, n, name)); log("scored", name)
# the planned run: keep the real tree's lower levels, then match on paper embeddings
main_m = tree_merges(P("results", "UF_random_prompts_all_base_blossom.json"))
for keep in (1, 2):
    name = f"main levels 0-{keep} + paper_centroid"
    f = os.path.join(OUT, f"main_keep{keep}_centroid.json")
    if os.path.exists(f):
        merges = [tuple(m) for m in json.load(open(f))]
    else:
        log(f"building {name}")
        merges = build(0.0, init=([m for m in main_m if m[2] <= keep], keep))
        json.dump(merges, open(f, "w"))
    rows.append(score(merges, n, name)); log("scored", name)
rnd = []
for t in range(3):
    o = list(range(n)); random.Random(t).shuffle(o); merges, layer, nid, lv = [], o, n, 0
    while len(layer) > 1:
        new = []; lv += 1
        for j in range(0, len(layer) - 1, 2):
            merges.append((nid, [layer[j], layer[j + 1]], lv)); new.append(nid); nid += 1
        if len(layer) % 2:
            new.append(layer[-1])
        layer = new
    rnd.append(score(merges, n, "random tree"))
rows.append({"method": "random tree", "dendrogram_purity": round(float(np.mean([r["dendrogram_purity"] for r in rnd])), 4),
             **{f"K{K}": {k: round(float(np.mean([r[f'K{K}'][k] for r in rnd])), 4) for k in ("nmi", "ari", "purity", "largest")}
                for K in Ks}})
json.dump({"classes": classes, "Ks": Ks, "rows": rows}, open(os.path.join(OUT, "report.json"), "w"), indent=1)

print(f"\n=== primary-area agreement ({n} papers, {C} areas); NMI / purity at each K, then dendrogram purity ===")
print(f"{'method':<40}" + "".join(f"  K={K:<3} NMI  pur " for K in Ks) + "  dendro")
for r in rows:
    print(f"{r['method']:<40}" + "".join(f"  {r[f'K{K}']['nmi']:.3f} {r[f'K{K}']['purity']:.3f}  " for K in Ks)
          + f"  {r['dendrogram_purity']:.3f}")
print(f"\nk-means for reference (flat, from step 3): " + ", ".join(
    f"K={K}: NMI {normalized_mutual_info_score(y, parts['kmeans'][str(K)]):.3f}" for K in Ks))
