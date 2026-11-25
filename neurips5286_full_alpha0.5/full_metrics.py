"""All metrics for the full 5,286-paper trees: the original tree (a = 1) and the new tree (a = 0.5).
Run by run_full_metrics.sh (started automatically when the new tree and its evaluation are finished).

Per level, for both trees (and k-means / balanced k-means / Ward with the same K at levels 3-10):
  review scores : eta^2 of rating, quality, clarity, significance, originality, random baseline (1,000 shuffles
                  with the same cluster sizes), excess, z, p                     (as in the earlier L3-L10 study)
  k-means match : ARI and NMI between each tree level and k-means / balanced k-means / Ward
  topics        : NMI with the OpenReview primary area
  description   : Prof. Chang's metric mean_c sum_g p(g|c) cos(desc_c, name_g), its shuffled baseline, excess,
                  contrastive, top-1 area, description -> own cluster retrieval (R@1, MRR), and the
                  "central paper" reference for trees and baselines
Whole tree      : Dasgupta cost (old, new, Ward tree, random balanced trees)
Writes analysis/full_metrics.json and analysis/full_metrics.md
"""
import json, os, statistics as st
import numpy as np, pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
from scipy.cluster.hierarchy import linkage
from tree_lib import Run, balanced_from

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, ".."); OUT = os.path.join(HERE, "analysis")
os.makedirs(OUT, exist_ok=True)
FIELDS = ["rating", "quality", "clarity", "significance", "originality"]; NPERM = 1000; rng = np.random.default_rng(0)
OLD = os.path.join(REPO, "results", "UF_random_prompts_all_base_blossom.json")
NEW = os.path.join(HERE, "runs", "full_a0.5", "results", "tree.json")

df = pd.read_csv(os.path.join(REPO, "data", "neurips_all.csv")); df = df[df["num_reviews"] >= 3].reset_index(drop=True)
np.random.seed(42); order = np.random.permutation(len(df)); SC, PID = {}, {}
for new_id, i in enumerate(order):
    row = df.iloc[i]; PID[new_id] = str(row["paper_id"]).strip()
    SC[new_id] = {f: st.mean([float(row[f"{f}_{j}"]) for j in range(1, 6) if not pd.isna(row.get(f"{f}_{j}"))]) for f in FIELDS}
META = json.load(open(os.path.join(REPO, "data", "openreview_meta.json")))
AREAS = sorted({v.get("primary_area") for v in META.values() if v.get("primary_area")}); AREA_TEXT = [a.replace("_", " ") for a in AREAS]

def unit(M): M = np.asarray(M, dtype=np.float64); return M / np.linalg.norm(M, axis=1, keepdims=True)
def eta2(lab, y):
    u, inv = np.unique(lab, return_inverse=True); cnt = np.bincount(inv); mu = y.mean()
    return ((np.bincount(inv, weights=y) ** 2 / cnt).sum() - len(y) * mu * mu) / ((y - mu) ** 2).sum()
def test(lab, y):
    e = eta2(lab, y); null = np.array([eta2(lab, rng.permutation(y)) for _ in range(NPERM)])
    return dict(eta2=float(e), random=float(null.mean()), excess=float(e - null.mean()),
                z=float((e - null.mean()) / null.std()), p=float((1 + (null >= e).sum()) / (NPERM + 1)))
def pgc(lab, A, K):
    P = np.zeros((K, len(AREAS)))
    for c, a in zip(lab, A): P[c, a] += 1
    return P / P.sum(1, keepdims=True)
def desc_scores(lab, D, A, Xn):
    K = D.shape[0]; P = pgc(lab, A, K); S = D @ GN.T; sir = float((P * S).sum(1).mean())
    null = np.array([(P * S[rng.permutation(K)]).sum(1).mean() for _ in range(NPERM)])
    C = unit(np.stack([Xn[lab == c].mean(0) for c in range(K)])); R = D @ C.T
    rank = (R > R[np.arange(K), np.arange(K)][:, None]).sum(1)
    return dict(sir_metric=sir, sir_random=float(null.mean()), sir_excess=float(sir - null.mean()),
                sir_z=float((sir - null.mean()) / (null.std() + 1e-12)), sir_p=float((1 + (null >= sir).sum()) / (NPERM + 1)),
                contrastive=float(((P * S).sum(1) - S.mean(1)).mean()), top1_area=float(np.mean(S.argmax(1) == P.argmax(1))),
                retrieval_r1=float(np.mean(rank == 0)), retrieval_mrr=float(np.mean(1.0 / (rank + 1))), retrieval_chance=1.0 / K)
def central(lab, A, Xn):
    K = lab.max() + 1; P = pgc(lab, A, K); D = []
    for c in range(K):
        idx = np.where(lab == c)[0]; m = unit(Xn[idx].mean(0, keepdims=True))[0]; D.append(Xn[idx[np.argmax(Xn[idx] @ m)]])
    S = unit(np.stack(D)) @ GN.T
    return dict(central_sir_metric=float((P * S).sum(1).mean()), central_top1_area=float(np.mean(S.argmax(1) == P.argmax(1))))
def dasgupta(groups, W):
    cost = 0.0
    for ch in groups:
        n = sum(len(g) for g in ch); s = 0.0
        for a in range(len(ch)):
            for b in range(a + 1, len(ch)): s += W[np.ix_(ch[a], ch[b])].sum()
        cost += n * s
    return cost
def tree_groups(r):
    G = []
    for k in range(1, r.L + 1):
        for n in r.levels[k]["nodes"]:
            ch = r.kids.get(n["id"], [])
            if len(ch) >= 2: G.append([np.array([r.pos[l] for l in r.leaves(c)]) for c in ch])
    return G
def ward_groups(X):
    Z = linkage(X, method="ward"); N = len(X); mem = {i: [i] for i in range(N)}; G = []
    for t, (a, b, _, _) in enumerate(Z):
        a, b = int(a), int(b); G.append([np.array(mem[a]), np.array(mem[b])]); mem[N + t] = mem.pop(a) + mem.pop(b)
    return G
def random_groups(N, r):
    G = []; stack = [r.permutation(N)]
    while stack:
        idx = stack.pop()
        if len(idx) < 2: continue
        h = len(idx) // 2; G.append([idx[:h], idx[h:]]); stack += [idx[:h], idx[h:]]
    return G

from sentence_transformers import SentenceTransformer
import torch
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda" if torch.cuda.is_available() else "cpu")
emb = lambda t: unit(model.encode(t, batch_size=256, convert_to_numpy=True, normalize_embeddings=True))
GN = emb(AREA_TEXT)

trees = {"old_a1": Run(None, tree_path=OLD, name="old_a1", cfg={"alpha": "1"}), "new_a0.5": Run(None, tree_path=NEW, name="new_a0.5", cfg={"alpha": "0.5"})}
part = json.load(open(os.path.join(HERE, "paper_emb", "partitions.json")))["paper_ids"]
E = np.load(os.path.join(HERE, "paper_emb", "paper_embeddings.npy")).astype(np.float64); row = {p: i for i, p in enumerate(part)}
leaf = trees["old_a1"].leaf_ids; assert sorted(leaf, key=str) == sorted(trees["new_a0.5"].leaf_ids, key=str)
X = E[[row[int(l)] if int(l) in row else row[l] for l in leaf]]; Xn = unit(X)       # rows in old-tree leaf order
for t in trees.values():                                                             # same paper order for both trees
    t.pos = {p: i for i, p in enumerate(leaf)}
Y = {f: np.array([SC[int(l)][f] for l in leaf]) for f in FIELDS}
A = np.array([AREAS.index((META.get(PID[int(l)]) or {}).get("primary_area") or "other") for l in leaf])

RES = {"levels": {}, "dasgupta": {}, "check": {}}
LV = list(range(1, min(t.L for t in trees.values())))
for k in LV:
    out = {}; labs = {}
    for name, t in trees.items():
        lab = t.labels(k); labs[name] = lab
        out[name] = dict(K=int(lab.max() + 1), sizes=[int(lab.min() if False else np.bincount(lab).min()), int(np.bincount(lab).max())],
                         **{f: test(lab, Y[f]) for f in FIELDS}, nmi_area=float(NMI(A, lab)),
                         **desc_scores(lab, emb(t.descriptions(k)), A, Xn), **central(lab, A, Xn))
    K = out["old_a1"]["K"]
    if 3 <= k <= 10:
        km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
        B = {"kmeans": km.labels_, "ward": AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X),
             "balanced_kmeans": balanced_from(X, km, np.bincount(labs["old_a1"]))}
        for m, lab in B.items():
            out[m] = dict(K=K, sizes=[int(np.bincount(lab).min()), int(np.bincount(lab).max())],
                          **{f: test(lab, Y[f]) for f in FIELDS}, nmi_area=float(NMI(A, lab)), **central(lab, A, Xn))
        for name in trees:
            out[name]["agreement"] = {m: {"ari": float(ARI(B[m], labs[name])), "nmi": float(NMI(B[m], labs[name]))} for m in B}
        out["ref_kmeans_vs_ward"] = {"ari": float(ARI(B["kmeans"], B["ward"])), "nmi": float(NMI(B["kmeans"], B["ward"]))}
    RES["levels"][k] = out; print("level", k, "K", K, flush=True)
RES["check"]["old_tree_rating_eta2_L4"] = RES["levels"][4]["old_a1"]["rating"]["eta2"]
RES["check"]["note"] = "earlier full-corpus study reported old tree L4 rating eta^2 = 0.0865"
W = np.clip(Xn @ Xn.T, 0, None); np.fill_diagonal(W, 0)
rnd = [dasgupta(random_groups(len(X), np.random.default_rng(100 + i)), W) for i in range(5)]
RES["dasgupta"] = {"random_mean": float(np.mean(rnd)), "ward": dasgupta(ward_groups(X), W),
                   **{n: dasgupta(tree_groups(t), W) for n, t in trees.items()}}

L = ["# Full 5,286-paper trees: old (a = 1) vs new (a = 0.5)", "",
     f"Check: old tree L4 rating eta^2 = {RES['check']['old_tree_rating_eta2_L4']:.4f} (earlier study: 0.0865).", ""]
COLS = ["old_a1", "new_a0.5", "kmeans", "balanced_kmeans", "ward"]
for f in FIELDS:
    L.append(f"## {f}: eta^2 / excess\n"); L.append("| Level (K) | old tree | new tree | k-means | balanced k-means | Ward |"); L.append("|---" * 6 + "|")
    for k in LV:
        o = RES["levels"][k]; L.append(f"| L{k} ({o['old_a1']['K']}) | " + " | ".join(f"{o[c][f]['eta2']:.4f} / {o[c][f]['excess']:+.4f}" if c in o else "-" for c in COLS) + " |")
    L.append("")
for key, title in [("sir_metric", "Prof. Chang's description metric"), ("sir_excess", "Description metric minus shuffled"), ("contrastive", "Contrastive"),
                   ("top1_area", "Top-1 area"), ("retrieval_r1", "Description -> own cluster, Recall@1"), ("nmi_area", "NMI with primary area")]:
    L.append(f"## {title}\n"); L.append("| Level (K) | old tree | new tree |"); L.append("|---|---|---|")
    for k in LV:
        o = RES["levels"][k]; L.append(f"| L{k} ({o['old_a1']['K']}) | {o['old_a1'][key]:.4f} | {o['new_a0.5'][key]:.4f} |")
    L.append("")
L.append("## Direct agreement with k-means (ARI), levels 3-10\n"); L.append("| Level (K) | old vs k-means | new vs k-means | old vs balanced | new vs balanced | old vs Ward | new vs Ward | k-means vs Ward |"); L.append("|---" * 8 + "|")
for k in LV:
    o = RES["levels"][k]
    if "agreement" not in o["old_a1"]: continue
    g = lambda n, m: o[n]["agreement"][m]["ari"]
    L.append(f"| L{k} ({o['old_a1']['K']}) | {g('old_a1','kmeans'):.4f} | {g('new_a0.5','kmeans'):.4f} | {g('old_a1','balanced_kmeans'):.4f} | {g('new_a0.5','balanced_kmeans'):.4f} | {g('old_a1','ward'):.4f} | {g('new_a0.5','ward'):.4f} | {o['ref_kmeans_vs_ward']['ari']:.4f} |")
d = RES["dasgupta"]; rm = d["random_mean"]
L += ["", "## Dasgupta cost (lower is better)\n", "| old tree | new tree | Ward tree | random balanced | old/random | new/random | Ward/random |", "|---|---|---|---|---|---|---|",
      f"| {d['old_a1']:.5g} | {d['new_a0.5']:.5g} | {d['ward']:.5g} | {rm:.5g} | {d['old_a1']/rm:.4f} | {d['new_a0.5']/rm:.4f} | {d['ward']/rm:.4f} |", ""]
json.dump(RES, open(os.path.join(OUT, "full_metrics.json"), "w"), indent=1)
open(os.path.join(OUT, "full_metrics.md"), "w").write("\n".join(L) + "\n")
print("FULL_METRICS_DONE ->", OUT)
