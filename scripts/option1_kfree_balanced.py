#!/usr/bin/env python
"""
Option 1 (Step 6a) - CPU only, no LLM.  Only writes results/experiments/option1/.

 A) K-FREE METRIC (no number of clusters needed).  For every NeurIPS primary area, look at EVERY node of a
    hierarchy, compute  |leaves(node) & area| / |leaves(node) | area|  (intersection over union) and keep the
    best node.  Average over the areas.  Same thing with author keywords (those used by >= 10 papers).
    Hierarchies: our trees, Ward, and a random balanced binary tree.
 B) BALANCED BASELINES at the same K as the tree levels:
    - balanced k-means (every cluster gets the same size +-1; optimal assignment in every iteration)
    - size-capped Ward (Ward merges, but a cluster may not grow beyond 1.25 * n / K)
    scored with the same flat metrics as step 5 next to k-means, Ward and our trees.
The primary areas / keywords are NOT used to build anything, only to score.
"""
import os, sys, json, time, math
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def P(*a): return os.path.join(ROOT, *a)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

KS = [5, 10, 20, 41, 82]
OUT = P("results", "experiments", "option1")


# ------------------------------------------------------------------ hierarchies (merge lists)
def tree_merges(path, pids):
    """merges of a real tree: [(new_id, [child ids], level)], leaves are positions 0..n-1 (same as step 5)"""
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


def ward_merges(X):
    from scipy.cluster.hierarchy import linkage
    Z = linkage(X, method="ward")
    n = len(X)
    return [(n + t, [int(Z[t, 0]), int(Z[t, 1])], t + 1) for t in range(len(Z))], Z


def random_balanced_merges(n, seed):
    rng = np.random.RandomState(seed)
    active = [int(a) for a in rng.permutation(n)]
    merges, nid, lvl = [], n, 1
    while len(active) > 1:
        rng.shuffle(active)
        new = []
        for i in range(0, len(active) - 1, 2):
            merges.append((nid, [active[i], active[i + 1]], lvl)); new.append(nid); nid += 1
        if len(active) % 2:
            new.append(active[-1])
        active, lvl = new, lvl + 1
    return merges


def partition_at_level(merges, n, K):
    """cut a hierarchy at the level whose number of nodes is closest to K (the tree levels have 82/41/20/10/5)"""
    counts, comps, lvl_of = {}, n, {}
    for nid, ch, lvl in merges:
        comps -= len(ch) - 1
        counts[lvl] = comps
    best = min(counts, key=lambda l: (abs(counts[l] - K), l))
    parent = list(range(n + len(merges)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for nid, ch, lvl in merges:
        if lvl <= best:
            for c in ch:
                parent[find(c)] = nid
    roots = np.array([find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1], counts[best], best


# ------------------------------------------------------------------ A) K-free metric
def kfree(merges, n, Y):
    """Y: n x C 0/1 matrix.  returns best IoU per category and size of the node that gives it"""
    C = Y.shape[1]
    total = n + len(merges)
    cnt = np.zeros((total, C), dtype=np.int32)
    size = np.zeros(total, dtype=np.int64)
    cnt[:n] = Y; size[:n] = 1
    for idx, (nid, ch, _) in enumerate(merges):
        assert nid == n + idx, "merge ids must be n, n+1, ..."
        cnt[nid] = cnt[ch].sum(0); size[nid] = size[ch].sum()
    S = Y.sum(0).astype(np.int64)
    iou = cnt / (size[:, None] + S[None, :] - cnt)
    arg = iou.argmax(0)
    return iou[arg, np.arange(C)], size[arg]


# ------------------------------------------------------------------ B) balanced baselines
def balanced_kmeans(X, K, iters=6, seed=0):
    from sklearn.cluster import KMeans
    from scipy.optimize import linear_sum_assignment
    n = len(X); cap = -(-n // K)
    km = KMeans(n_clusters=K, n_init=3, random_state=seed).fit(X)
    C = km.cluster_centers_.copy(); lab = None
    sq = (X ** 2).sum(1)[:, None]
    for it in range(iters):
        D = np.maximum(sq + (C ** 2).sum(1)[None, :] - 2 * X @ C.T, 0)
        _, col = linear_sum_assignment(np.repeat(D, cap, axis=1))   # K*cap slots >= n, each cluster has cap slots
        new = col // cap
        if lab is not None and (new == lab).all():
            break
        lab = new
        for k in range(K):
            m = X[lab == k]
            if len(m):
                C[k] = m.mean(0)
    return lab


def capped_ward(X, K, cap_factor=1.25):
    """Ward (Lance-Williams) that never creates a cluster larger than cap; cap grows by 10% only if stuck"""
    n = len(X)
    sq = (X ** 2).sum(1)
    D = 0.5 * np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)    # Ward cost of merging two singletons
    np.fill_diagonal(D, np.inf)
    size = np.ones(n); alive = np.ones(n, bool); lab = np.arange(n)
    cap = math.ceil(cap_factor * n / K)

    def row_best(i):
        ok = alive & (size + size[i] <= cap); ok[i] = False
        v = np.where(ok, D[i], np.inf)
        a = int(v.argmin()); return a, v[a]

    def all_rows():
        ra = np.full(n, -1); rm = np.full(n, np.inf)
        for k in np.where(alive)[0]:
            ra[k], rm[k] = row_best(k)
        return ra, rm

    rowarg, rowmin = all_rows()
    clusters = n
    while clusters > K:
        i = int(rowmin.argmin())
        if not np.isfinite(rowmin[i]):
            cap = int(math.ceil(cap * 1.1)) + 1
            rowarg, rowmin = all_rows()
            continue
        j = int(rowarg[i])
        ni, nj, dij = size[i], size[j], D[i, j]
        newrow = ((size + ni) * D[i] + (size + nj) * D[j] - size * dij) / (size + ni + nj)
        size[i] = ni + nj; alive[j] = False; lab[lab == j] = i
        D[i, :] = newrow; D[:, i] = newrow; D[i, i] = np.inf
        D[j, :] = np.inf; D[:, j] = np.inf
        rowmin[j] = np.inf; rowarg[j] = -1
        clusters -= 1
        need = alive & ((rowarg == i) | (rowarg == j)); need[i] = True
        for k in np.where(need)[0]:
            rowarg[k], rowmin[k] = row_best(k)
        ok = alive & (size + size[i] <= cap); ok[i] = False
        cand = np.where(ok, newrow, np.inf)
        better = (cand < rowmin) & ~need
        rowmin[better] = cand[better]; rowarg[better] = i
    return np.unique(lab, return_inverse=True)[1]


# ------------------------------------------------------------------ flat scores (same idea as step 5)
def flat_scores(lab, y, kwsets, idf, n_pairs=20000, seed=0):
    from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
    lab = np.unique(np.asarray(lab), return_inverse=True)[1]
    n, K = len(lab), int(lab.max()) + 1
    sizes = np.bincount(lab)
    members = [np.where(lab == c)[0] for c in range(K)]
    pur = sum(np.bincount(y[m]).max() for m in members) / n
    w = sizes * (sizes - 1) / 2.0
    rng = np.random.RandomState(seed)
    cl = rng.choice(K, n_pairs, p=w / w.sum())
    plain, wtd = [], []
    for c in cl:
        a, b = rng.choice(members[c], 2, replace=False)
        A, B = kwsets[a], kwsets[b]
        U = A | B
        if not U:
            continue
        I = A & B
        plain.append(len(I) / len(U))
        wtd.append(sum(idf[k] for k in I) / sum(idf[k] for k in U))
    return {"K": K, "nmi": float(normalized_mutual_info_score(y, lab)), "ari": float(adjusted_rand_score(y, lab)),
            "purity": float(pur), "kw": float(np.mean(plain)), "kw_tfidf": float(np.mean(wtd)),
            "size_min": int(sizes.min()), "size_max": int(sizes.max())}


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


_X = None
def _bk_worker(K):
    t = time.time(); lab = balanced_kmeans(_X, K); return K, lab, time.time() - t


# ------------------------------------------------------------------ main
def main():
    import pandas as pd
    from sklearn.metrics import normalized_mutual_info_score
    os.makedirs(OUT, exist_ok=True)
    meta = json.load(open(P("data", "openreview_meta.json")))
    parts = json.load(open(P("results", "experiments", "baselines", "partitions.json")))
    pids = parts["paper_ids"]; n = len(pids)
    E = np.load(P("results", "experiments", "baselines", "paper_embeddings.npy")).astype(np.float64)
    assert len(E) == n
    X = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    df = pd.read_csv(P("data", "neurips_all.csv"))
    df = df[df["num_reviews"] >= 3].reset_index(drop=True)
    np.random.seed(42)
    order = np.random.permutation(len(df))
    id2pid = {new_id: str(df.iloc[i]["paper_id"]).strip() for new_id, i in enumerate(order)}
    area = [meta[id2pid[p]]["primary_area"] for p in pids]
    classes = sorted(set(area)); y = np.array([classes.index(a) for a in area])
    kwsets = [frozenset(k.strip().lower() for k in (meta[id2pid[p]].get("keywords") or []) if k and k.strip()) for p in pids]
    dfc = defaultdict(int)
    for s in kwsets:
        for k in s:
            dfc[k] += 1
    idf = {k: math.log(n / v) for k, v in dfc.items()}
    log(f"{n} papers, {len(classes)} primary areas, {len(dfc)} distinct keywords")

    ward_m, Z = ward_merges(X)
    from scipy.cluster.hierarchy import fcluster
    chk_k = normalized_mutual_info_score(y, np.array(parts["kmeans"]["41"]))
    chk_w = normalized_mutual_info_score(y, fcluster(Z, 41, "maxclust"))
    log(f"SANITY  NMI k-means K=41: {chk_k:.3f} (report: 0.282)   Ward K=41: {chk_w:.3f} (report: 0.283)")
    if abs(chk_k - 0.282) > 0.01 or abs(chk_w - 0.283) > 0.01:
        log("WARNING: sanity numbers differ from the report - the paper-id mapping or embeddings may not match. STOP and check.")

    # ---------------- hierarchies
    hier = {}
    for name, path in [("tree (main)", P("results", "UF_random_prompts_all_base_blossom.json")),
                       ("tree (level-aware)", P("results", "experiments", "level_aware", "UF_random_prompts_all_base_blossom.json")),
                       ("tree (centroid+level-aware)", P("results", "experiments", "centroid_la", "UF_random_prompts_all_base_blossom.json"))]:
        if os.path.exists(path):
            hier[name] = tree_merges(path, pids); log("loaded", name, len(hier[name]), "merges")
    hier["Ward"] = ward_m
    rnd = [random_balanced_merges(n, s) for s in range(3)]

    Y_area = np.eye(len(classes), dtype=np.int32)[y]
    kw_keep = sorted(k for k, v in dfc.items() if v >= 10)
    kidx = {k: j for j, k in enumerate(kw_keep)}
    Y_kw = np.zeros((n, len(kw_keep)), dtype=np.int32)
    for i, s in enumerate(kwsets):
        for k in s:
            if k in kidx:
                Y_kw[i, kidx[k]] = 1
    S_area = Y_area.sum(0); S_kw = Y_kw.sum(0)
    log(f"keywords used by >= 10 papers: {len(kw_keep)}")

    kf = {}
    for name, m in list(hier.items()) + [("random balanced tree", None)]:
        if m is None:
            res = [(kfree(r, n, Y_area), kfree(r, n, Y_kw)) for r in rnd]
            a_iou = np.mean([r[0][0] for r in res], 0); a_sz = np.median([r[0][1] for r in res], 0)
            k_iou = np.mean([r[1][0] for r in res], 0)
        else:
            (a_iou, a_sz), (k_iou, _) = kfree(m, n, Y_area), kfree(m, n, Y_kw)
        kf[name] = {"area_macro": float(a_iou.mean()), "area_micro": float((a_iou * S_area).sum() / S_area.sum()),
                    "kw_macro": float(k_iou.mean()), "kw_micro": float((k_iou * S_kw).sum() / S_kw.sum()),
                    "per_area_iou": [float(v) for v in a_iou], "per_area_best_node_size": [int(v) for v in a_sz]}
        log(f"K-free  {name:<30} area macro {kf[name]['area_macro']:.3f}  micro {kf[name]['area_micro']:.3f}   keywords macro {kf[name]['kw_macro']:.3f}")

    # ---------------- balanced baselines
    global _X
    _X = X
    bk, t0 = {}, time.time()
    nproc = int(os.environ.get("NPROC", "1"))
    log(f"balanced k-means for K={KS} (NPROC={nproc}) ...")
    if nproc > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(nproc) as ex:
            for K, lab, dt in ex.map(_bk_worker, KS):
                bk[K] = lab; log(f"  balanced k-means K={K}: {dt:.0f}s")
    else:
        for K in KS:
            _, bk[K], dt = _bk_worker(K); log(f"  balanced k-means K={K}: {dt:.0f}s")
    cw = {}
    for K in KS:
        t = time.time(); cw[K] = capped_ward(X, K); log(f"  size-capped Ward K={K}: {time.time() - t:.0f}s")

    flat = []
    for K in KS:
        cands = []
        for tname in ("tree (main)", "tree (level-aware)", "tree (centroid+level-aware)"):
            if tname in hier:
                lab, cnt, lvl = partition_at_level(hier[tname], n, K)
                cands.append((tname, lab))
        km_lab = parts["kmeans"].get(str(K)) if isinstance(parts.get("kmeans"), dict) else None
        if isinstance(km_lab, (list, tuple, np.ndarray)) and len(km_lab) == n:
            cands.append(("k-means", np.array(km_lab)))
        else:
            log(f"  (k-means K={K} from partitions.json not usable, skipped)")
        cands += [("Ward", fcluster(Z, K, "maxclust")), ("balanced k-means", bk[K]), ("size-capped Ward (~1.25n/K)", cw[K])]
        for name, lab in cands:
            r = flat_scores(lab, y, kwsets, idf); r.update(method=name, K_target=K); flat.append(r)
    rand_pairs = flat_scores(np.zeros(n, dtype=int), y, kwsets, idf)

    # ---------------- report
    md = ["# Option 1 - K-free metric and balanced baselines", "",
          f"{n} papers, {len(classes)} NeurIPS primary areas.  Areas and keywords are used only for scoring.", "",
          "## A) K-free metric (best node per area, intersection over union; higher is better)", "",
          "For every primary area, every node of the hierarchy is scored and the best one is kept; no K is needed. "
          "Macro = mean over areas, micro = weighted by area size. Keywords: those used by >= 10 papers.", ""]
    md += [md_table(["Hierarchy", "Areas (macro)", "Areas (micro)", "Keywords (macro)", "Keywords (micro)"],
                    [[k, f"{v['area_macro']:.3f}", f"{v['area_micro']:.3f}", f"{v['kw_macro']:.3f}", f"{v['kw_micro']:.3f}"] for k, v in kf.items()]), ""]
    names = list(kf)
    md += ["Per primary area (best IoU; in brackets the size of the best node):", ""]
    rows = []
    for c, cname in enumerate(classes):
        rows.append([cname, int(S_area[c])] + [f"{kf[k]['per_area_iou'][c]:.2f} ({kf[k]['per_area_best_node_size'][c]})" for k in names])
    md += [md_table(["Primary area", "Papers"] + names, rows), "",
           "## B) Balanced baselines (same flat metrics as step 5)", "",
           f"Reference: two random papers have keyword overlap {rand_pairs['kw']:.3f} (TF-IDF {rand_pairs['kw_tfidf']:.3f}). "
           "Cluster sizes are the smallest / largest cluster.", ""]
    for K in KS:
        md += [f"**K = {K}**", "", md_table(["Method", "NMI", "ARI", "Purity", "Keyword overlap", "Keyword overlap (TF-IDF)", "Cluster sizes"],
               [[r["method"], f"{r['nmi']:.3f}", f"{r['ari']:.3f}", f"{r['purity']:.3f}", f"{r['kw']:.3f}", f"{r['kw_tfidf']:.3f}",
                 f"{r['size_min']}-{r['size_max']}"] for r in flat if r["K_target"] == K]), ""]
    open(os.path.join(OUT, "option1_report.md"), "w").write("\n".join(md))
    json.dump({"kfree": kf, "flat": flat, "classes": classes, "random_pairs": rand_pairs},
              open(os.path.join(OUT, "option1_report.json"), "w"), indent=1)
    print("\n" + "\n".join(md))
    log("saved:", os.path.join(OUT, "option1_report.md"), "and .json", f"(total {time.time() - t0:.0f}s for the baselines)")


if __name__ == "__main__":
    main()
