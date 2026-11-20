"""Analysis of all finished 256-paper runs (CPU only, a few minutes).

    python analyze.py [--repo ..] [--perm 1000]

Reads   runs/*/results/tree.json (+ eval_outputs/tree_eval.json), subsets/s*/, ../data/neurips_all.csv,
        ../data/openreview_meta.json (primary areas, optional)
Writes  analysis/results.json, analysis/tables.md, analysis/fig_*.png
Measures, per run and tree level:
  review scores : eta^2 (5 scores), random eta^2 (same sizes, shuffled scores), excess, z, p
  baselines     : k-means, Ward, balanced k-means (tree sizes) on the same 256 papers and the same K
  text quality  : entail_2 (in-tree), faithfulness, informativeness, specificity (post-hoc), words per node
  topics        : NMI with primary areas per level, dendrogram purity (whole tree)
"""
import json, os, sys, glob, math, statistics as st
from collections import defaultdict
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(sys.argv[sys.argv.index("--repo") + 1]) if "--repo" in sys.argv else os.path.join(HERE, "..")
NPERM = int(sys.argv[sys.argv.index("--perm") + 1]) if "--perm" in sys.argv else 1000
OUT = os.path.join(HERE, "analysis"); os.makedirs(OUT, exist_ok=True)
FIELDS = ["rating", "quality", "clarity", "significance", "originality"]
rng = np.random.default_rng(42)

# ---------------------------------------------------------------- scores for all 5,286 papers (same as experiments_report.py)
df = pd.read_csv(os.path.join(REPO, "data", "neurips_all.csv"))
df = df[df["num_reviews"] >= 3].reset_index(drop=True)
np.random.seed(42); order = np.random.permutation(len(df))
SC, PID = {}, {}
for new_id, i in enumerate(order):
    row = df.iloc[i]; PID[new_id] = str(row["paper_id"]).strip()
    SC[new_id] = {f: st.mean([float(row[f"{f}_{j}"]) for j in range(1, 6) if not pd.isna(row.get(f"{f}_{j}"))]) for f in FIELDS}
mp = os.path.join(REPO, "data", "openreview_meta.json")
META = json.load(open(mp)) if os.path.exists(mp) else {}

# ---------------------------------------------------------------- helpers
def eta2(lab, y):
    u, inv = np.unique(lab, return_inverse=True); cnt = np.bincount(inv); mu = y.mean()
    ssb = (np.bincount(inv, weights=y) ** 2 / cnt).sum() - len(y) * mu * mu
    return ssb / ((y - mu) ** 2).sum()
def test(lab, y):
    e = eta2(lab, y); null = np.array([eta2(lab, rng.permutation(y)) for _ in range(NPERM)])
    return dict(eta2=float(e), random=float(null.mean()), excess=float(e - null.mean()),
                z=float((e - null.mean()) / null.std()), p=float((1 + (null >= e).sum()) / (NPERM + 1)))
def nmi(a, b):
    from sklearn.metrics import normalized_mutual_info_score
    return float(normalized_mutual_info_score(a, b))

class Run:
    def __init__(self, d):
        self.name = os.path.basename(d); self.cfg = json.load(open(os.path.join(d, "config.json")))
        t = json.load(open(os.path.join(d, "results", "tree.json"))); self.levels = t["levels"]; self.L = len(self.levels) - 1
        self.by = {n["id"]: n for l in self.levels for n in l["nodes"]}
        self.level_of = {n["id"]: k for k, l in enumerate(self.levels) for n in l["nodes"]}
        self.kids = defaultdict(list)
        for k in range(self.L):
            nxt = {n["id"] for n in self.levels[k + 1]["nodes"]}; listed = defaultdict(list)
            for n in self.levels[k + 1]["nodes"]:
                for c in n.get("children") or []: listed[c].append(n["id"])
            for n in self.levels[k]["nodes"]:
                par = [p for p in (n.get("parent") or []) if p in nxt] or listed.get(n["id"], [])
                if par: self.kids[par[0]].append(n["id"])
        ep = os.path.join(d, "results", "eval_outputs", "tree_eval.json")
        self.ev = json.load(open(ep))["levels"] if os.path.exists(ep) else None
        self.leaf_ids = [n["id"] for n in self.levels[0]["nodes"]]
    def leaves(self, i):
        out, stack = [], [i]
        while stack:
            j = stack.pop(); ch = self.kids.get(j, []) if self.level_of[j] > 0 else []
            if ch: stack.extend(ch)
            else: out.append(j)
        return out
    def labels(self, k):
        pos = {p: i for i, p in enumerate(self.leaf_ids)}; lab = np.full(len(pos), -1)
        for c, n in enumerate(self.levels[k]["nodes"]):
            for l in self.leaves(n["id"]): lab[pos[l]] = c
        assert (lab >= 0).all(); return lab
    def text_quality(self, k):
        ns = self.levels[k]["nodes"]; ev = self.ev[k]["nodes"] if self.ev else []
        m = lambda xs: (lambda v: round(st.mean(v), 4) if v else None)([x for x in xs if isinstance(x, (int, float))])
        return dict(words=round(st.mean(len(str(n["prompt"]).split()) for n in ns), 1),
                    entail_2=m(n.get("entail_2") for n in ns), faithfulness=m(n.get("faithfulness1") for n in ev),
                    informativeness=m(n.get("informativeness1") for n in ev),
                    spec_informativeness=m(n.get("specificity_informativeness") for n in ev))
    def dendrogram_purity(self, area):
        anc = {}
        for l in self.leaf_ids:
            path, x = [l], l
            while True:
                ps = [p for p in self.kids if x in self.kids[p]]
                if not ps: break
                x = ps[0]; path.append(x)
            anc[l] = path
        tot = cnt = 0
        for i, a in enumerate(self.leaf_ids):
            for b in self.leaf_ids[i + 1:]:
                if area.get(a) is None or area.get(a) != area.get(b): continue
                sa = set(anc[a]); lca = next(x for x in anc[b] if x in sa)
                lv = self.leaves(lca); same = sum(1 for z in lv if area.get(z) == area[a])
                tot += same / len(lv); cnt += 1
        return tot / cnt if cnt else None

def balanced_from(X, km, sizes, iters=10):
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

# ---------------------------------------------------------------- runs
runs = [Run(d) for d in sorted(glob.glob(os.path.join(HERE, "runs", "*"))) if os.path.exists(os.path.join(d, "results", ".tree_done"))]
print("finished runs:", [r.name for r in runs], flush=True)
from sklearn.cluster import KMeans, AgglomerativeClustering
RES = {"runs": {}, "baselines": {}}
for seed in sorted({int(r.cfg["seed"]) for r in runs}):
    orig = json.load(open(os.path.join(HERE, "subsets", f"s{seed}", "orig_ids.json")))
    X = np.load(os.path.join(HERE, "subsets", f"s{seed}", "paper_emb", "paper_embeddings.npy")).astype(np.float64)
    Y = {f: np.array([SC[o][f] for o in orig]) for f in FIELDS}
    area = {k: (META.get(PID[o]) or {}).get("primary_area") for k, o in enumerate(orig)}
    A = np.array([area[k] or "none" for k in range(len(orig))])
    base_run = next((r for r in runs if int(r.cfg["seed"]) == seed and r.cfg["alpha"] in ("1", "1.0")), None)
    for r in [x for x in runs if int(x.cfg["seed"]) == seed]:
        assert r.leaf_ids == list(range(len(orig)))
        rows = []
        for k in range(1, r.L):
            lab = r.labels(k)
            rows.append(dict(level=k, K=int(lab.max() + 1), **{f: test(lab, Y[f]) for f in FIELDS},
                             nmi_area=nmi(A, lab) if META else None, **r.text_quality(k)))
        RES["runs"][r.name] = dict(config=r.cfg, levels=rows, dendrogram_purity=r.dendrogram_purity(area) if META else None)
        print(r.name, "done", flush=True)
    if base_run:
        brow = []
        for k in range(1, base_run.L):
            K = int(base_run.labels(k).max() + 1); sizes = np.bincount(base_run.labels(k))
            km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
            P = {"kmeans": km.labels_, "ward": AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X),
                 "balanced_kmeans": balanced_from(X, km, sizes)}
            for m, lab in P.items():
                sz = np.bincount(lab)
                brow.append(dict(level=k, K=K, method=m, size_min=int(sz.min()), size_max=int(sz.max()),
                                 **{f: test(lab, Y[f]) for f in FIELDS}, nmi_area=nmi(A, lab) if META else None))
        RES["baselines"][f"s{seed}"] = brow
json.dump(RES, open(os.path.join(OUT, "results.json"), "w"), indent=1)

# ---------------------------------------------------------------- tables
L = []
def fmt(x, d=4): return "-" if x is None else f"{x:.{d}f}"
for seed in sorted(RES["baselines"]):
    L.append(f"\n## Seed {seed[1:]}: review scores (rating) by level\n")
    names = [n for n in RES["runs"] if n.startswith(seed + "_")]
    L.append("| Level (K) | " + " | ".join(names) + " | k-means | Ward | balanced k-means |")
    L.append("|---" * (len(names) + 4) + "|")
    for k in range(1, 8):
        cells = []
        for n in names:
            lv = [x for x in RES["runs"][n]["levels"] if x["level"] == k]
            cells.append(fmt(lv[0]["rating"]["eta2"]) + f" (z {lv[0]['rating']['z']:.1f})" if lv else "-")
        b = {x["method"]: x for x in RES["baselines"][seed] if x["level"] == k}
        if not b: continue
        K = next(iter(b.values()))["K"]
        L.append(f"| L{k} ({K}) | " + " | ".join(cells) + " | " + " | ".join(fmt(b[m]["rating"]["eta2"]) for m in ["kmeans", "ward", "balanced_kmeans"]) + " |")
L.append("\n## Text quality and topics (mean over levels 1-7)\n")
L.append("| Run | entail_2 | faithfulness | informativeness | spec. inform. | NMI area | dendrogram purity |")
L.append("|---|---|---|---|---|---|---|")
for n, r in RES["runs"].items():
    m = lambda key: (lambda v: st.mean(v) if v else None)([x[key] for x in r["levels"] if x.get(key) is not None])
    L.append(f"| {n} | {fmt(m('entail_2'))} | {fmt(m('faithfulness'))} | {fmt(m('informativeness'))} | {fmt(m('spec_informativeness'))} | {fmt(m('nmi_area'))} | {fmt(r['dendrogram_purity'])} |")
open(os.path.join(OUT, "tables.md"), "w").write("\n".join(L))
print("\n".join(L))

# ---------------------------------------------------------------- figure: eta^2 per level for every alpha (seed 1) + baselines
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for seed in sorted(RES["baselines"]):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for n, r in RES["runs"].items():
        if not n.startswith(seed + "_"): continue
        ks = [x["level"] for x in r["levels"]]
        ax[0].plot(ks, [x["rating"]["eta2"] for x in r["levels"]], "o-", label=n.split("_", 1)[1])
        ax[1].plot(ks, [x["rating"]["excess"] for x in r["levels"]], "o-", label=n.split("_", 1)[1])
    for m, sty in [("kmeans", "s--"), ("ward", "^--"), ("balanced_kmeans", "d--")]:
        q = [x for x in RES["baselines"][seed] if x["method"] == m]
        ax[0].plot([x["level"] for x in q], [x["rating"]["eta2"] for x in q], sty, color="grey", alpha=0.7, label=m)
        ax[1].plot([x["level"] for x in q], [x["rating"]["excess"] for x in q], sty, color="grey", alpha=0.7, label=m)
    ax[0].set_title("η² (rating)"); ax[1].set_title("η² minus random (same sizes)")
    for a in ax: a.set_xlabel("tree level"); a.grid(alpha=0.3)
    ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_eta2_{seed}.png"), dpi=200)
print("ANALYSIS_DONE ->", OUT)
