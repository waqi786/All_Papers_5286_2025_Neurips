"""
Report for the three follow-up experiments (in the order agreed with the supervisor: 1 -> 4 -> 3).

    python scripts/experiments_report.py

  Step 1  level-aware prompt      results/experiments/level_aware/      vs. the main tree
  Step 4  research areas vs. NeurIPS review scores (main tree; level-aware tree too when finished)
  Step 3  flat baselines (k-means, Ward, c-TF-IDF keywords)   results/experiments/baselines/

Every part is computed from the files that exist; parts whose results are not finished yet are
reported as "pending". Writes docs/EXPERIMENTS.md, docs/experiments/*.svg (+ png/ at 3840x2160),
results/experiments/report.json and the <!-- EXPERIMENTS_START --> block of README.md.
"""
import csv, difflib, json, math, os, random, statistics as st
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
FIG = P("docs", "experiments")
os.makedirs(os.path.join(FIG, "png"), exist_ok=True)
FIELDS = ["rating", "quality", "clarity", "significance", "originality"]
RNG = np.random.default_rng(42)
N_PERM = 1000


# ============================================================== loading
class TreeRun:
    def __init__(self, name, tree_path):
        self.name, self.path = name, tree_path
        d = json.load(open(tree_path))
        self.levels = d["levels"]
        self.config = d.get("config") or {}
        self.L = len(self.levels) - 1
        self.by = {n["id"]: n for l in self.levels for n in l["nodes"]}
        self.level_of = {n["id"]: k for k, l in enumerate(self.levels) for n in l["nodes"]}
        self.kids = defaultdict(list)                  # one parent per node
        for k in range(self.L):
            nxt = {n["id"] for n in self.levels[k + 1]["nodes"]}
            listed = defaultdict(list)
            for n in self.levels[k + 1]["nodes"]:
                for c in n.get("children") or []:
                    listed[c].append(n["id"])
            for n in self.levels[k]["nodes"]:
                par = [p for p in (n.get("parent") or []) if p in nxt] or listed.get(n["id"], [])
                if par:
                    self.kids[par[0]].append(n["id"])
        ev = os.path.join(os.path.dirname(tree_path), "eval_outputs", os.path.basename(tree_path)[:-5] + "_eval.json")
        self.eval = None
        if os.path.exists(ev):
            e = json.load(open(ev))["levels"]
            done = sum(1 for l in e[1:] for n in l["nodes"] if n.get("_eval_done"))
            total = sum(len(l["nodes"]) for l in e[1:])
            if done == total and total:
                self.eval = e
        self.finished = (self.config.get("progress") or {}).get("post") is True

    def leaves_under(self, i):
        out, stack = [], [i]
        while stack:
            j = stack.pop()
            ch = self.kids.get(j, []) if self.level_of[j] > 0 else []
            if ch:
                stack.extend(ch)
            else:
                out.append(j)
        return out

    def partition(self, k):
        """paper id -> index of its ancestor node at level k"""
        lab = {}
        for c, n in enumerate(self.levels[k]["nodes"]):
            for leaf in self.leaves_under(n["id"]):
                lab[leaf] = c
        return lab


def mean_or_none(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(st.mean(xs), 4) if xs else None


ID2PID = {}          # tree paper id -> OpenReview paper id


def paper_scores():
    """paper id -> {field: mean over reviewers}; ids follow scripts/make_input.py exactly."""
    import pandas as pd
    df = pd.read_csv(P("data", "neurips_all.csv"))
    df = df[df["num_reviews"] >= 3].reset_index(drop=True)
    np.random.seed(42)
    order = np.random.permutation(len(df))
    out = {}
    for new_id, i in enumerate(order):
        row, sc = df.iloc[i], {}
        ID2PID[new_id] = str(row["paper_id"]).strip()
        for f in FIELDS:
            v = [float(row[f"{f}_{j}"]) for j in range(1, 6) if f"{f}_{j}" in df.columns and not pd.isna(row[f"{f}_{j}"])]
            sc[f] = st.mean(v) if v else None
        out[new_id] = sc
    return out


main = TreeRun("main", P("results", "UF_random_prompts_all_base_blossom.json"))
la_path = P("results", "experiments", "level_aware", "UF_random_prompts_all_base_blossom.json")
la = TreeRun("level_aware", la_path) if os.path.exists(la_path) else None
la_done = bool(la and la.finished and la.L >= 3)
ca_path = P("results", "experiments", "centroid_la", "UF_random_prompts_all_base_blossom.json")
ca = TreeRun("centroid_la", ca_path) if os.path.exists(ca_path) else None
ca_done = bool(ca and ca.finished and ca.L >= 3)
scores = paper_scores()
L = main.L
report = {"step1_level_aware": {}, "step4_review_scores": {}, "step3_baselines": {}, "step5_metadata": {}}

_embedder = []
def embed(texts):
    if not _embedder:
        from sentence_transformers import SentenceTransformer
        _embedder.append(SentenceTransformer("all-mpnet-base-v2", device="cpu"))
    X = _embedder[0].encode(texts, batch_size=32, convert_to_numpy=True, show_progress_bar=False)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


# ============================================================== step 1: level-aware vs main
def level_rows(run):
    rows = []
    for k in range(1, run.L + 1):
        ns = run.levels[k]["nodes"]
        ex = near = 0
        for n in ns:
            ch = [str(run.by[c]["prompt"]) for c in n.get("children") or [] if c in run.by]
            p = str(n["prompt"])
            if p in ch:
                ex += 1
            elif ch and max(difflib.SequenceMatcher(None, p[:600], c[:600]).ratio() for c in ch) > 0.8:
                near += 1
        ev = run.eval[k]["nodes"] if run.eval else []
        rows.append({"level": k, "nodes": len(ns), "words": round(st.mean(len(str(n["prompt"]).split()) for n in ns), 1),
                     "near_copies": near, "exact_copies": ex,
                     "entail_1": mean_or_none(n.get("entail_1") for n in ns), "entail_2": mean_or_none(n.get("entail_2") for n in ns),
                     "faithfulness": mean_or_none(n.get("faithfulness1") for n in ev),
                     "informativeness": mean_or_none(n.get("informativeness1") for n in ev),
                     "spec_faithfulness": mean_or_none(n.get("specificity_faithfulness") for n in ev),
                     "spec_informativeness": mean_or_none(n.get("specificity_informativeness") for n in ev)})
    return rows


def balance(run, top=6):
    """How evenly a parent leans on its two children: mean |cos(parent, child A) - cos(parent, child B)|
    for the parents of the top `top` levels (0 = perfectly balanced)."""
    out = {}
    for k in range(max(2, run.L - top + 1), run.L + 1):
        trip = [(n["prompt"], run.by[n["children"][0]]["prompt"], run.by[n["children"][1]]["prompt"])
                for n in run.levels[k]["nodes"] if len(n.get("children") or []) >= 2]
        if not trip:
            continue
        E = embed([t for tr in trip for t in tr]).reshape(len(trip), 3, -1)
        gaps = [abs(float(e[0] @ e[1] - e[0] @ e[2])) for e in E]
        out[k] = round(st.mean(gaps), 4)
    return out


s1 = report["step1_level_aware"]
s1["status"] = "finished" if la_done else ("running" if la else "not started")
s1["main"] = {"levels": level_rows(main), "balance": balance(main), "root": main.levels[-1]["nodes"][0]["prompt"],
              "below_root": [n["prompt"] for n in main.levels[-2]["nodes"]]}
if la_done:
    s1["level_aware"] = {"levels": level_rows(la), "balance": balance(la), "root": la.levels[-1]["nodes"][0]["prompt"],
                         "below_root": [n["prompt"] for n in la.levels[-2]["nodes"]], "eval_finished": la.eval is not None}
elif la:
    s1["level_aware_progress"] = la.config.get("progress")


# ============================================================== step 4: research areas vs review scores
def eta2(labels, vals):
    """share of the variance of `vals` explained by the groups in `labels` (0..1)"""
    y = np.asarray(vals, float); g = np.asarray(labels, int)
    mu = y.mean(); tot = ((y - mu) ** 2).sum()
    if tot == 0:
        return 0.0
    n = np.bincount(g); s_ = np.bincount(g, weights=y); m = n > 0
    between = float((s_[m] ** 2 / n[m]).sum() - len(y) * mu ** 2)
    return between / float(tot)


def eta2_test(lab, field):
    ids = [i for i in lab if scores.get(i, {}).get(field) is not None]
    labels = np.array([lab[i] for i in ids]); vals = np.array([scores[i][field] for i in ids])
    obs = eta2(labels, vals)
    perm = labels.copy()
    null = []
    for _ in range(N_PERM):
        RNG.shuffle(perm); null.append(eta2(perm, vals))
    return {"eta2": round(obs, 4), "random_mean": round(float(np.mean(null)), 4),
            "p_value": round((1 + sum(x >= obs for x in null)) / (N_PERM + 1), 4), "papers": len(ids)}


def pair_test(run, field="rating", n_random=20000):
    """Are the two papers merged at level 1 closer in review score than random pairs?"""
    d = []
    for n in run.levels[1]["nodes"]:
        ch = [c for c in run.kids.get(n["id"], []) if scores.get(c, {}).get(field) is not None]
        if len(ch) >= 2:
            d.append(abs(scores[ch[0]][field] - scores[ch[1]][field]))
    pool = [i for i in scores if scores[i].get(field) is not None]
    rr = random.Random(42)
    rnd = [abs(scores[a][field] - scores[b][field]) for a, b in (rr.sample(pool, 2) for _ in range(n_random))]
    obs = st.mean(d)
    # permutation: how often is a random set of the same number of pairs this close?
    arr = np.array(rnd); sims = [arr[RNG.integers(0, len(arr), len(d))].mean() for _ in range(N_PERM)]
    return {"pairs": len(d), "mean_abs_diff_pairs": round(obs, 4), "mean_abs_diff_random": round(float(arr.mean()), 4),
            "p_value": round((1 + sum(x <= obs for x in sims)) / (N_PERM + 1), 4)}


def areas(run, k):
    lab = run.partition(k)
    groups = defaultdict(list)
    for i, c in lab.items():
        if scores.get(i, {}).get("rating") is not None:
            groups[c].append(scores[i]["rating"])
    out = []
    for c, v in groups.items():
        sd = st.pstdev(v) if len(v) > 1 else 0.0
        out.append({"node": run.levels[k]["nodes"][c]["id"], "papers": len(v), "mean_rating": round(st.mean(v), 3),
                    "ci95": round(1.96 * sd / math.sqrt(len(v)), 3), "text": run.levels[k]["nodes"][c]["prompt"]})
    return sorted(out, key=lambda a: -a["mean_rating"])


AREA_LEVELS = [k for k in range(max(1, L - 6), L - 1)]      # e.g. levels 6..10 (82 .. 5 areas)
AREA_LEVEL = L - 4                                           # e.g. level 8 (20 areas) for the ranking
s4 = report["step4_review_scores"]
for run in [main] + ([la] if la_done else []) + ([ca] if ca_done else []):
    r = {"by_level": {}, "pairs_level1": pair_test(run), "areas_level": AREA_LEVEL, "areas": areas(run, AREA_LEVEL)}
    for k in AREA_LEVELS:
        lab = run.partition(k)
        r["by_level"][k] = {"areas": len(run.levels[k]["nodes"]), **{f: eta2_test(lab, f) for f in FIELDS}}
    s4[run.name] = r


# ============================================================== step 3: baselines
B = P("results", "experiments", "baselines")
s3 = report["step3_baselines"]
have_parts = os.path.exists(os.path.join(B, "partitions.json")) and os.path.exists(os.path.join(B, "paper_embeddings.npy"))
s3["status"] = "finished" if os.path.exists(os.path.join(B, ".done")) else ("running" if have_parts else "not started")
if have_parts:
    from sklearn.metrics import silhouette_score
    parts = json.load(open(os.path.join(B, "partitions.json")))
    X = np.load(os.path.join(B, "paper_embeddings.npy"))
    pid = parts["paper_ids"]; pos = {p: i for i, p in enumerate(pid)}
    rat = [scores[p]["rating"] for p in pid]

    def quality(labels):
        labels = np.asarray(labels)
        cen = {c: X[labels == c].mean(axis=0) for c in np.unique(labels)}
        coh = float(np.mean([X[i] @ (cen[l] / np.linalg.norm(cen[l])) for i, l in enumerate(labels)]))
        sizes = np.bincount(labels); p_ = sizes / sizes.sum()
        return {"silhouette": round(float(silhouette_score(X, labels, metric="cosine")), 4), "cohesion": round(coh, 4),
                "eta2_rating": round(eta2(labels, rat), 4),
                "size_balance": round(float(-(p_ * np.log(p_)).sum() / math.log(len(sizes))), 4),
                "largest_cluster_share": round(float(sizes.max() / sizes.sum()), 4)}

    def llm_metrics(eval_levels, k):
        ns = eval_levels[k]["nodes"]
        return {"faithfulness": mean_or_none(n.get("faithfulness1") for n in ns),
                "informativeness": mean_or_none(n.get("informativeness1") for n in ns),
                "spec_faithfulness": mean_or_none(n.get("specificity_faithfulness") for n in ns),
                "spec_informativeness": mean_or_none(n.get("specificity_informativeness") for n in ns)}

    rows = []
    for K, lvl in sorted(parts["tree_levels"].items(), key=lambda x: int(x[0])):
        lvl = int(lvl)
        cands = [("tree (main)", main)] + ([("tree (level-aware)", la)] if la_done else []) + ([("tree (centroid+level-aware)", ca)] if ca_done else [])
        for name, run in cands:
            lab = run.partition(lvl)
            row = {"K": int(K), "method": name, **quality([lab[p] for p in pid])}
            if run.eval:
                row.update(llm_metrics(run.eval, lvl))
            rows.append(row)
        for m in ("kmeans", "ward"):
            row = {"K": int(K), "method": {"kmeans": "k-means", "ward": "Ward"}[m], **quality(parts[m][K])}
            for rep in ("llm", "keywords"):
                f = os.path.join(B, "eval_outputs", f"{m}_K{K}_{rep}_eval.json")
                if os.path.exists(f):
                    e = json.load(open(f))["levels"]
                    if all(n.get("_eval_done") for n in e[1]["nodes"]):
                        rows.append({**row, "method": row["method"] + (" + LLM summary" if rep == "llm" else " + keywords"),
                                     **llm_metrics(e, 1)})
            rows.append(row)
    s3["rows"] = rows


# ============================================================== step 5: NeurIPS primary areas + keywords
META = P("data", "openreview_meta.json")
s5 = report["step5_metadata"]
s5["status"] = "not started"
if os.path.exists(META):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    meta = json.load(open(META))
    area_of = {i: (meta.get(p) or {}).get("primary_area") for i, p in ID2PID.items()}
    norm_kw = lambda k: " ".join(k.lower().replace("-", " ").split())
    kw_of = {i: frozenset(norm_kw(k) for k in (meta.get(p) or {}).get("keywords") or [] if norm_kw(k)) for i, p in ID2PID.items()}
    # TF-IDF weight of a keyword: every paper lists a keyword at most once (tf = 1), so the weight is its
    # IDF = log(N / number of papers with that keyword); common keywords count little, rare shared ones a lot
    from collections import Counter
    _df = Counter(k for v in kw_of.values() for k in v)
    _N = sum(1 for v in kw_of.values() if v)
    IDF = {k: math.log(_N / d) for k, d in _df.items()}
    lab_ids = sorted(i for i, a in area_of.items() if a)
    classes = sorted({area_of[i] for i in lab_ids}); cidx = {c: j for j, c in enumerate(classes)}
    s5.update(status="finished", papers_with_area=len(lab_ids), areas=len(classes),
              papers_with_keywords=sum(1 for v in kw_of.values() if v),
              area_sizes={c: sum(1 for i in lab_ids if area_of[i] == c) for c in classes})
    y_true = [area_of[i] for i in lab_ids]

    def purity(y, lab):
        tab = defaultdict(lambda: defaultdict(int))
        for a, l in zip(y, lab):
            tab[l][a] += 1
        return sum(max(v.values()) for v in tab.values()) / len(y)

    def kw_overlap(groups, n_pairs=20000, weighted=False):
        """mean (TF-IDF weighted) Jaccard of the keyword sets of two papers from the same cluster"""
        rr = random.Random(7)
        groups = [[i for i in g if kw_of.get(i)] for g in groups]
        groups = [g for g in groups if len(g) > 1]
        w = [len(g) * (len(g) - 1) for g in groups]
        tot = []
        for g in rr.choices(groups, weights=w, k=n_pairs):
            a, b = rr.sample(g, 2)
            A, Bk = kw_of[a], kw_of[b]
            if weighted:
                den = sum(IDF[k] for k in A | Bk)
                tot.append(sum(IDF[k] for k in A & Bk) / den if den else 0.0)
            else:
                tot.append(len(A & Bk) / len(A | Bk))
        return round(float(np.mean(tot)), 4)

    pool = [i for i in ID2PID if kw_of.get(i)]
    s5["keyword_overlap_random_pairs"] = kw_overlap([pool])
    s5["keyword_tfidf_random_pairs"] = kw_overlap([pool], weighted=True)
    s5["top_keywords"] = [[k, d] for k, d in _df.most_common(15)]

    def flat_scores(lab_of):
        lab = [lab_of[i] for i in lab_ids]
        groups = defaultdict(list)
        for i, l in lab_of.items():
            groups[l].append(i)
        return {"nmi": round(float(normalized_mutual_info_score(y_true, lab)), 4),
                "ari": round(float(adjusted_rand_score(y_true, lab)), 4),
                "purity": round(purity(y_true, lab), 4), "keyword_overlap": kw_overlap(list(groups.values())),
                "keyword_tfidf": kw_overlap(list(groups.values()), weighted=True)}

    rows5 = []
    tl = parts["tree_levels"] if have_parts else {str(len(main.levels[k]["nodes"])): k for k in AREA_LEVELS}
    for K, lvl in sorted(tl.items(), key=lambda x: int(x[0])):
        lvl = int(lvl)
        for name, run in [("tree (main)", main)] + ([("tree (level-aware)", la)] if la_done else []) + ([("tree (centroid+level-aware)", ca)] if ca_done else []):
            rows5.append({"K": int(K), "method": name, **flat_scores(run.partition(lvl))})
        if have_parts:
            for m, nm in (("kmeans", "k-means"), ("ward", "Ward")):
                rows5.append({"K": int(K), "method": nm, **flat_scores({p: l for p, l in zip(parts["paper_ids"], parts[m][K])})})
        base = main.partition(lvl); ids_ = list(base); labs = [base[i] for i in ids_]
        rnd = []
        for t in range(10):
            sh = labs[:]; random.Random(t).shuffle(sh); rnd.append(flat_scores(dict(zip(ids_, sh))))
        rows5.append({"K": int(K), "method": "random (same sizes)",
                      **{k: round(float(np.mean([r[k] for r in rnd])), 4) for k in ("nmi", "ari", "purity", "keyword_overlap", "keyword_tfidf")}})
    s5["rows"] = rows5

    # dendrogram purity: for two papers of the same primary area, how pure is the smallest subtree containing both?
    C = len(classes)
    def dp_from_merges(leaf_vec, merges):
        """merges: list of (node, [child nodes]) bottom-up; leaf_vec: node -> class-count vector"""
        cnt = dict(leaf_vec); num = 0.0
        for node, ch in merges:
            vecs = [cnt[c] for c in ch if c in cnt]
            if not vecs:
                continue
            tot = np.sum(vecs, axis=0); size = tot.sum()
            pairs = (tot ** 2 - np.sum([v ** 2 for v in vecs], axis=0)) / 2      # same-class pairs whose LCA is this node
            if size > 0:
                num += float((pairs * tot / size).sum())
            cnt[node] = tot
        y = np.bincount([cidx[area_of[i]] for i in lab_ids], minlength=C)
        return round(num / float((y * (y - 1) / 2).sum()), 4)

    def leaf_vectors(ids):
        out = {}
        for i in ids:
            v = np.zeros(C)
            if area_of.get(i):
                v[cidx[area_of[i]]] = 1
            out[i] = v
        return out

    def tree_merges(run):
        return [(n["id"], run.kids.get(n["id"], [])) for k in range(1, run.L + 1) for n in run.levels[k]["nodes"]]

    dp = {"tree (main)": dp_from_merges(leaf_vectors(ID2PID), tree_merges(main))}
    if la_done:
        dp["tree (level-aware)"] = dp_from_merges(leaf_vectors(ID2PID), tree_merges(la))
    if ca_done:
        dp["tree (centroid+level-aware)"] = dp_from_merges(leaf_vectors(ID2PID), tree_merges(ca))
    if have_parts:
        from scipy.cluster.hierarchy import linkage
        Z = linkage(X, method="ward")
        n = len(pid)
        lv = {j: leaf_vectors([pid[j]])[pid[j]] for j in range(n)}
        dp["Ward"] = dp_from_merges(lv, [(n + t, [int(Z[t, 0]), int(Z[t, 1])]) for t in range(len(Z))])
    rv = []
    for t in range(5):                                      # random binary tree over the same papers
        order = list(ID2PID); random.Random(t).shuffle(order)
        merges, layer, nxt = [], order, 10 ** 7
        while len(layer) > 1:
            new = []
            for j in range(0, len(layer) - 1, 2):
                merges.append((nxt, [layer[j], layer[j + 1]])); new.append(nxt); nxt += 1
            if len(layer) % 2:
                new.append(layer[-1])
            layer = new
        rv.append(dp_from_merges(leaf_vectors(ID2PID), merges))
    dp["random tree"] = round(float(np.mean(rv)), 4)
    s5["dendrogram_purity"] = dp

json.dump(report, open(P("results", "experiments", "report.json"), "w"), indent=1, ensure_ascii=False)

# ============================================================== figures
BLUE, ORANGE, RED, GREEN, PURPLE = "#2a78d6", "#eb6834", "#e34948", "#008300", "#6250d6"
INK, INK2, GRID, BG = "#1a1a1a", "#5a5955", "#e8e7e2", "#ffffff"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "svg.fonttype": "path",
                     "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "legend.fontsize": 12.5,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.edgecolor": INK, "axes.linewidth": 1.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "legend.frameon": False, "patch.edgecolor": INK, "patch.linewidth": 1.3,
                     "figure.facecolor": BG, "savefig.facecolor": BG})
figs = []


def save(fig, name, title, sub):
    fig.suptitle(title, x=0.015, y=0.975, ha="left", va="top", fontweight="bold", fontsize=24)
    fig.text(0.015, 0.915, sub, ha="left", va="top", fontsize=15, color=INK2, style="italic")
    fig.tight_layout(rect=(0.005, 0.005, 0.995, 0.9))
    fig.savefig(os.path.join(FIG, name + ".svg")); fig.savefig(os.path.join(FIG, "png", name + ".png"), dpi=240)
    plt.close(fig); figs.append(name); print("figure:", name)


def panel(ax, letter, text):
    ax.set_title(f"({letter})  {text}", loc="left", fontsize=17, fontweight="bold", pad=10)


def line(ax, rows, key, color, label, marker="o", ls="-"):
    pts = [(r["level"], r[key]) for r in rows if r.get(key) is not None]
    if pts:
        ax.plot(*zip(*pts), color=color, lw=2.8, ls=ls, marker=marker, ms=9, mec=INK, mew=1.3, label=label, zorder=3)


# E1 - level-aware vs main
mr = s1["main"]["levels"]; lr = s1.get("level_aware", {}).get("levels")
fig, axs = plt.subplots(2, 2, figsize=(16, 9))
for ax, (key, lab, letter, ylim) in zip(axs.flat, [("words", "words per summary", "a", None), ("entail_2", "entail$_2$", "b", 1.3),
                                                   ("faithfulness", "faithfulness", "c", 1.3), ("spec_faithfulness", "specificity: faithfulness (lower = more specific)", "d", 1.3)]):
    line(ax, mr, key, BLUE, "main tree (same prompt at every level)")
    if lr:
        line(ax, lr, key, ORANGE, "level-aware prompt", marker="s", ls="--")
    ax.set_xticks(range(1, L + 1)); ax.set_xlabel(f"tree level ({L} = root)")
    if ylim:
        ax.set_ylim(0, ylim); ax.set_yticks([0, .2, .4, .6, .8, 1])
    else:
        ax.set_ylim(0, max([r[key] for r in mr] + [r[key] for r in (lr or [])]) * 1.45)
    panel(ax, letter, lab); ax.legend(loc="upper center", ncol=2, fontsize=11.5)
save(fig, "step1_level_aware", "Step 1.  Level-aware prompt vs. the same prompt at every level",
     "Levels 0-2 are shared; from level 3 on the level-aware prompt asks for broader text at higher levels"
     if lr else "Level-aware run still in progress - only the main tree is shown")

# E2 - review scores vs areas
r4 = s4["main"]
fig, axs = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axs[0]
ks = sorted(r4["by_level"], key=int)
x = np.arange(len(ks)); w = 0.38
ax.bar(x - w / 2, [r4["by_level"][k]["rating"]["eta2"] for k in ks], w, color=BLUE, label="tree areas")
ax.bar(x + w / 2, [r4["by_level"][k]["rating"]["random_mean"] for k in ks], w, color="#c9c8c3", label="random areas (same sizes)")
for i, k in enumerate(ks):
    pv = r4["by_level"][k]["rating"]["p_value"]
    ax.annotate(f"p={pv:.3f}" if pv >= 0.001 else "p<0.001", (i - w / 2, r4["by_level"][k]["rating"]["eta2"]), xytext=(0, 4),
                textcoords="offset points", ha="center", fontsize=11, fontweight="bold")
ax.set_xticks(x, [f"L{k}\n{r4['by_level'][k]['areas']} areas" for k in ks]); ax.set_ylabel("share of rating variance explained (η²)")
ax.set_ylim(0, max(r4["by_level"][k]["rating"]["eta2"] for k in ks) * 1.35 + 1e-3); ax.grid(axis="x", visible=False)
ax.legend(loc="upper left"); panel(ax, "a", "Do tree areas differ in review score?")
ax = axs[1]
ar = r4["areas"]; sel = ar[:5] + ar[-5:]
y = np.arange(len(sel))[::-1]
ax.barh(y, [a["mean_rating"] for a in sel], xerr=[a["ci95"] for a in sel], color=[BLUE] * 5 + [ORANGE] * 5, height=0.66,
        error_kw={"ecolor": INK, "lw": 1.4, "capsize": 4})
allm = st.mean(v["rating"] for v in scores.values() if v["rating"] is not None)
ax.axvline(allm, color=RED, lw=1.6, ls=":")
lo = min(a["mean_rating"] - a["ci95"] for a in sel); hi = max(a["mean_rating"] + a["ci95"] for a in sel)
ax.set_xlim(lo - 0.3, hi + 0.15)
ax.set_yticks(y, [(" ".join(a["text"].split()[:7]) + " …")[:52] + f"  (n={a['papers']})" for a in sel], fontsize=10.5)
ax.set_xlabel("mean reviewer rating (± 95 % CI)"); ax.grid(axis="y", visible=False)
panel(ax, "b", f"Top and bottom areas (level {AREA_LEVEL})")
save(fig, "step4_review_scores", "Step 4.  Research areas of the tree vs. NeurIPS review scores",
     f"η² = share of the rating variance explained by the areas; p from {N_PERM} random relabellings; red line = mean of all papers")

# E3 - baselines
if s3.get("rows"):
    rows = s3["rows"]
    meths = [m for m in ["tree (main)", "tree (level-aware)", "k-means", "Ward"] if any(r["method"] == m for r in rows)]
    cols = {"tree (main)": BLUE, "tree (level-aware)": ORANGE, "k-means": PURPLE, "Ward": GREEN}
    Ks = sorted({r["K"] for r in rows})
    fig, axs = plt.subplots(1, 2, figsize=(16, 9))
    ax = axs[0]
    for m in meths:
        pts = [(K, next(r["silhouette"] for r in rows if r["K"] == K and r["method"] == m)) for K in Ks]
        ax.plot(*zip(*pts), color=cols[m], lw=2.8, marker="o", ms=9, mec=INK, label=m)
    ax.set_xscale("log"); ax.set_xticks(Ks, [str(k) for k in Ks]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([], minor=True); ax.set_xlabel("number of clusters K (= nodes of a tree level)")
    ax.set_ylabel("silhouette (cosine, higher = tighter clusters)"); ax.legend(loc="best"); panel(ax, "a", "Cluster quality in embedding space")
    ax = axs[1]
    base_k = {r["K"] for r in rows if r["method"].endswith(("LLM summary", "keywords")) and r.get("faithfulness") is not None}
    llm = [r for r in rows if r.get("faithfulness") is not None and r["K"] in base_k]
    if llm:
        names = []
        for r in llm:
            nm = f"{r['method']}  K={r['K']}"
            if nm not in names:
                names.append(nm)
        y = np.arange(len(names))[::-1]; h = 0.26
        for j, (key, c, lab) in enumerate([("faithfulness", BLUE, "faithfulness"), ("informativeness", ORANGE, "informativeness"),
                                           ("spec_faithfulness", "#c9c8c3", "specificity: faithfulness (lower = better)")]):
            vals = [next(r[key] for r in llm if f"{r['method']}  K={r['K']}" == nm) for nm in names]
            ax.barh(y + (1 - j) * h, vals, h, color=c, label=lab)
        ax.set_yticks(y, names, fontsize=10.5); ax.set_xlim(0, 1); ax.set_xlabel("mean score (Qwen2.5-3B judge)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=11); ax.grid(axis="y", visible=False)
    else:
        ax.axis("off"); ax.text(0.5, 0.5, "LLM evaluation of the baselines is still running", ha="center", fontsize=16, color=INK2)
    panel(ax, "b", "Same LLM metrics as the tree")
    save(fig, "step3_baselines", "Step 3.  The tree vs. flat clustering baselines",
         "k-means and Ward use the same paper embeddings; K matches the node count of a tree level")


# E5 - NeurIPS primary areas + keywords
if s5.get("rows"):
    rows = s5["rows"]
    cols = {"tree (main)": BLUE, "tree (level-aware)": ORANGE, "k-means": PURPLE, "Ward": GREEN, "random (same sizes)": "#9a9a95"}
    Ks = sorted({r["K"] for r in rows})
    fig, axs = plt.subplots(1, 3, figsize=(16, 9), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for ax, key, lab, letter in [(axs[0], "nmi", "NMI with the NeurIPS primary area", "a"),
                                 (axs[1], "keyword_tfidf", "TF-IDF weighted keyword overlap", "b")]:
        for m, c in cols.items():
            pts = [(r["K"], r[key]) for r in rows if r["method"] == m]
            if pts:
                ax.plot(*zip(*pts), color=c, lw=2.8, marker="o", ms=9, mec=INK, label=m, ls="--" if m.startswith("random") else "-")
        if key == "keyword_tfidf":
            ax.axhline(s5["keyword_tfidf_random_pairs"], color=RED, lw=1.4, ls=":")
        ax.set_xscale("log"); ax.set_xticks(Ks, [str(k) for k in Ks]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([], minor=True); ax.set_xlabel("number of clusters K"); ax.set_ylabel(lab)
        ax.set_ylim(0, max(r[key] for r in rows) * 1.3)
        panel(ax, letter, ["Match with primary areas", "Shared author keywords"][letter == "b"])
    axs[0].legend(loc="upper left", fontsize=11)
    ax = axs[2]
    dpv = s5["dendrogram_purity"]; names = list(dpv)
    ax.bar(range(len(names)), [dpv[n] for n in names], 0.66, color=[cols.get(n, "#9a9a95") for n in names])
    for j, n in enumerate(names):
        ax.annotate(f"{dpv[n]:.3f}", (j, dpv[n]), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=12, fontweight="bold")
    def _xl(n):
        return (n.replace("tree (centroid+level-aware)", "tree\ncentroid+\nlevel-\naware").replace("tree (level-aware)", "tree\nlevel-\naware").replace("tree (main)", "tree\nmain").replace("random tree", "random\ntree"))
    ax.set_xticks(range(len(names)), [_xl(n) for n in names], fontsize=9.5)
    ax.set_ylim(0, max(dpv.values()) * 1.3); ax.set_ylabel("dendrogram purity"); ax.grid(axis="x", visible=False)
    panel(ax, "c", "Whole hierarchy")
    save(fig, "step5_metadata", "Step 5.  Clusters vs. NeurIPS primary areas and author keywords",
         f"{s5['papers_with_area']:,} papers with one of {s5['areas']} primary areas (OpenReview); higher is better in all panels")

# ============================================================== EXPERIMENTS.md
f2 = lambda v: "–" if v is None else f"{v:.2f}"
md = ["# Follow-up experiments", "",
      "Order agreed with the supervisor: **1 → 4 → 3** (the costly \"include original papers\" idea was dropped).",
      "Everything below is generated by `scripts/experiments_report.py` from the result files.", "",
      "| Step | Question | Status |", "|---|---|---|",
      f"| 1 | Does a level-aware prompt keep the top of the tree general and balanced? | {s1['status']} |",
      "| 4 | Do the research areas of the tree differ in NeurIPS review scores? | finished (main tree) |",
      f"| 3 | Is the tree better than flat clustering (k-means, Ward, BERTopic-style keywords)? | {s3['status']} |",
      f"| 5 | Do the clusters match the NeurIPS primary areas and author keywords? | {s5['status']} |"] + (["| 6a | Do balanced baselines and a K-free metric change the picture? | finished |"] if os.path.exists(P("results", "experiments", "option1", "option1_report.json")) else []) + [""]

md += ["## Step 1 - Level-aware prompt", "",
       "**What changes:** the NeurIPS common-abstract prompt is kept, and from level 2 on it gets extra rules that depend on "
       "the level: each input already summarizes about 2^level papers; levels 2-4 ask for the shared sub-field, levels 5-7 "
       "for the broad research area, levels 8+ for one general theme of at most 25 words, and every level asks to give both "
       "children equal weight. Levels 0-2 are copied from the main tree, so both trees start from the same papers and pairs.", ""]
if lr:
    md += ["![Step 1](experiments/step1_level_aware.svg)", "",
           "| Level | Words (main / level-aware) | entail₂ | Faithfulness | Informativeness | Spec. faithfulness | Balance gap* |",
           "|---:|---|---|---|---|---|---|"]
    bm, bl = s1["main"]["balance"], s1["level_aware"]["balance"]
    for a, b in zip(mr, lr):
        k = a["level"]
        md.append(f"| {k} | {a['words']:.0f} / {b['words']:.0f} | {f2(a['entail_2'])} / {f2(b['entail_2'])} | "
                  f"{f2(a['faithfulness'])} / {f2(b['faithfulness'])} | {f2(a['informativeness'])} / {f2(b['informativeness'])} | "
                  f"{f2(a['spec_faithfulness'])} / {f2(b['spec_faithfulness'])} | {f2(bm.get(k))} / {f2(bl.get(k))} |")
    md += ["", "\\* Balance gap = mean |cos(parent, child A) − cos(parent, child B)| over the parents of that level "
           "(0 = the parent is equally close to both children).", "",
           "**Root - main tree:**", f"> {s1['main']['root']}", "", "**Root - level-aware:**", f"> {s1['level_aware']['root']}", ""]
    if not s1["level_aware"]["eval_finished"]:
        md += ["*The post-hoc evaluation of the level-aware tree is still running; its columns fill in when it finishes.*", ""]
else:
    prog = s1.get("level_aware_progress")
    md += [f"*Running on the cluster - progress: {prog}.*" if prog else "*Not started yet.*", ""]

r4 = s4["main"]
md += ["## Step 4 - Research areas vs. NeurIPS review scores", "",
       "**Method:** every paper keeps its mean reviewer score; the papers under each node of a level form one research area. "
       f"η² is the share of the score variance that the areas explain; the p-value compares it with {N_PERM} random "
       "relabellings of the papers into areas of the same sizes.", "",
       "![Step 4](experiments/step4_review_scores.svg)", "",
       "| Level | Areas | η² rating (random) | p | η² quality | η² clarity | η² significance | η² originality |",
       "|---:|---:|---|---|---|---|---|---|"]
for k in sorted(r4["by_level"], key=int):
    b = r4["by_level"][k]
    md.append(f"| {k} | {b['areas']} | {b['rating']['eta2']:.3f} ({b['rating']['random_mean']:.3f}) | {b['rating']['p_value']:.3f} | "
              + " | ".join(f"{b[f]['eta2']:.3f}" for f in FIELDS[1:]) + " |")
pt = r4["pairs_level1"]
md += ["", f"**Level-1 pairs:** the two papers merged first differ by **{pt['mean_abs_diff_pairs']:.2f}** rating points on average, "
       f"random pairs by **{pt['mean_abs_diff_random']:.2f}** (p = {pt['p_value']:.3f}, {pt['pairs']:,} pairs).", "",
       f"**Highest and lowest rated areas at level {AREA_LEVEL}** (mean rating ± 95 % CI):", "",
       "| Rank | Papers | Mean rating | Area summary |", "|---:|---:|---|---|"]
for i, a in enumerate(r4["areas"]):
    if i < 5 or i >= len(r4["areas"]) - 5:
        md.append(f"| {i + 1} | {a['papers']} | {a['mean_rating']:.2f} ± {a['ci95']:.2f} | {' '.join(a['text'].split())[:220]} |")
md.append("")
if "level_aware" in s4:
    md += [f"Level-aware tree: η² rating at the same levels = " +
           ", ".join(f"L{k}: {s4['level_aware']['by_level'][k]['rating']['eta2']:.3f}" for k in sorted(s4['level_aware']['by_level'], key=int)), ""]

md += ["## Step 3 - Flat clustering baselines", "",
       "**Method:** k-means and Ward clustering on the same all-mpnet-base-v2 paper embeddings, with K equal to the node count "
       "of a tree level. Each cluster is described either by a Qwen2.5-7B common abstract of its 8 most central papers or by "
       "BERTopic-style c-TF-IDF keywords, and is judged by the **same** Qwen2.5-3B post-hoc evaluation as the tree "
       "(2 sampled papers per cluster + the closest outside paper).", ""]
if s3.get("rows"):
    md += ["![Step 3](experiments/step3_baselines.svg)", "",
           "| K | Method | Silhouette | Cohesion | η² rating | Size balance | Largest cluster | Faithful. | Informat. | Spec. faithful. | Spec. informat. |",
           "|---:|---|---|---|---|---|---|---|---|---|---|"]
    for r in s3["rows"]:
        md.append(f"| {r['K']} | {r['method']} | {r['silhouette']:.3f} | {r['cohesion']:.3f} | {r['eta2_rating']:.3f} | "
                  f"{r['size_balance']:.2f} | {100 * r['largest_cluster_share']:.0f} % | {f2(r.get('faithfulness'))} | "
                  f"{f2(r.get('informativeness'))} | {f2(r.get('spec_faithfulness'))} | {f2(r.get('spec_informativeness'))} |")
    md += ["", "Silhouette / cohesion: tightness in embedding space (higher = tighter). Size balance: normalized entropy of the "
           "cluster sizes (1 = all equal). Specificity: lower = the description fits its own cluster, not the nearest outside paper.", ""]
    if s3["status"] != "finished":
        md += ["*The LLM part of the baselines is still running; the LLM columns fill in when it finishes.*", ""]
else:
    md += ["*Running on the cluster.*", ""]
md += ["## Step 5 - NeurIPS primary areas and keywords", "",
       "**Idea (from the supervisor):** OpenReview gives every paper a NeurIPS *primary area* and author *keywords*. "
       "They are human labels, independent of the embeddings and of the LLM judge, so they can compare the clusterings "
       "directly: NMI / ARI / purity with the primary area at every K, the mean keyword overlap (Jaccard) of two papers in "
       "the same cluster, and **dendrogram purity** for whole hierarchies (for two papers of the same area: how pure is "
       "the smallest subtree that contains both).", ""]
if s5.get("rows"):
    md += [f"Data: {s5['papers_with_area']:,} of {len(ID2PID):,} papers have a primary area ({s5['areas']} areas), "
           f"{s5['papers_with_keywords']:,} have keywords (`data/openreview_meta.json`, from `scripts/fetch_openreview_meta.py`).", "",
           "![Step 5](experiments/step5_metadata.svg)", "",
           "| K | Method | NMI | ARI | Purity | Keyword overlap | Keyword overlap (TF-IDF) |", "|---:|---|---|---|---|---|---|"]
    for r in s5["rows"]:
        md.append(f"| {r['K']} | {r['method']} | {r['nmi']:.3f} | {r['ari']:.3f} | {r['purity']:.3f} | {r['keyword_overlap']:.3f} | {r['keyword_tfidf']:.3f} |")
    md += ["", f"Two random papers: keyword overlap {s5['keyword_overlap_random_pairs']:.3f}, TF-IDF weighted {s5['keyword_tfidf_random_pairs']:.3f}. "
           "TF-IDF weighting: a keyword's weight is log(N / papers with that keyword), so very common keywords "
           "(e.g. " + ", ".join(k for k, _ in s5["top_keywords"][:3]) + ") count little and rare shared keywords count a lot.", "",
           "| Hierarchy | Dendrogram purity |", "|---|---|"] + \
          [f"| {k} | {v:.3f} |" for k, v in s5["dendrogram_purity"].items()] + [""]
else:
    md += ["*Not run yet: `python scripts/fetch_openreview_meta.py`, then `python scripts/experiments_report.py`.*", ""]
_o1_path = P("results", "experiments", "option1", "option1_report.json")
if os.path.exists(_o1_path):
    import json as _json
    o1 = _json.load(open(_o1_path))
    md += ["## Step 6a - Balanced baselines and a K-free metric", "",
           "Suggested by the supervisor. (1) Balanced baselines show whether the gap to k-means / Ward comes from the "
           "equal-size constraint of the tree. (2) A K-free metric removes the number of clusters K. CPU only, no LLM: "
           "`scripts/option1_kfree_balanced.py`, full tables in `results/experiments/option1/option1_report.md`. "
           "Primary areas and keywords are used only to score, never to build a clustering.", "",
           "**K-free metric.** For every primary area, every node of a hierarchy is scored with "
           "intersection / union (leaves of the node vs. papers of the area) and the best node is kept. "
           "Macro = mean over the areas, micro = weighted by area size. Keywords: those used by at least 10 papers.", "",
           "| Hierarchy | Areas (macro) | Areas (micro) | Keywords (macro) | Keywords (micro) |", "|---|---|---|---|---|"]
    md += [f"| {k} | {v['area_macro']:.3f} | {v['area_micro']:.3f} | {v['kw_macro']:.3f} | {v['kw_micro']:.3f} |"
           for k, v in o1["kfree"].items()]
    md += ["", "**Balanced baselines** (same metrics as step 5). Balanced k-means has equal-size clusters; "
           "size-capped Ward does not let a cluster grow beyond about 1.25 n/K.", "",
           "| K | Method | NMI | ARI | Purity | Keyword overlap | Keyword overlap (TF-IDF) | Cluster sizes |",
           "|---:|---|---|---|---|---|---|---|"]
    for r in o1["flat"]:
        if r["K_target"] in (41, 82):
            md.append(f"| {r['K_target']} | {r['method']} | {r['nmi']:.3f} | {r['ari']:.3f} | {r['purity']:.3f} | "
                      f"{r['kw']:.3f} | {r['kw_tfidf']:.3f} | {r['size_min']}-{r['size_max']} |")
    _f41 = {r["method"]: r for r in o1["flat"] if r["K_target"] == 41}
    if all(m in _f41 for m in ("k-means", "balanced k-means", "tree (centroid+level-aware)")):
        md += ["", f"At K=41, making k-means balanced lowers its NMI by {_f41['k-means']['nmi'] - _f41['balanced k-means']['nmi']:.3f}; "
               f"balanced k-means is {_f41['balanced k-means']['nmi'] - _f41['tree (centroid+level-aware)']['nmi']:.3f} NMI above the tree. "
               "So the equal-size constraint is not the main reason for the gap."]
    md += [""]
md += ["## Reproduce", "", "```bash",
       "python scripts/seed_experiment.py level_aware --keep 2      # step 1: start from the main tree's levels 0-2",
       "sbatch -J level_aware -o logs/slurm_level_aware_%j.log -e logs/slurm_level_aware_%j.err \\",
       "       --export=ALL,EXP=level_aware scripts/run_pipeline.sh",
       "sbatch scripts/run_baselines.sh                             # step 3",
       "python scripts/fetch_openreview_meta.py                     # step 5: primary areas + keywords from OpenReview",
       "python scripts/option1_kfree_balanced.py                    # step 6a: balanced baselines + K-free metric (CPU only)",
       "python scripts/experiments_report.py                        # steps 4, 5, 6a + this report",
       "bash scripts/exp_status.sh                                  # progress of the running experiments", "```", ""]
open(P("docs", "EXPERIMENTS.md"), "w").write("\n".join(md))
print("wrote docs/EXPERIMENTS.md")

# README block
readme = P("README.md")
if os.path.exists(readme):
    s = open(readme, encoding="utf-8").read()
    a, b = s.find("<!-- EXPERIMENTS_START"), s.find("<!-- EXPERIMENTS_END -->")
    if a != -1 and b != -1:
        top = min(r4["by_level"], key=lambda k: (r4["by_level"][k]["rating"]["p_value"], -r4["by_level"][k]["rating"]["eta2"]))
        lines = ["<!-- EXPERIMENTS_START (generated by scripts/experiments_report.py - do not edit by hand) -->",
                 "| Step | Experiment | Status | Headline |", "|---:|---|---|---|",
                 f"| 1 | Level-aware prompt | {s1['status']} | " +
                 (f"root: {len(s1['level_aware']['root'].split())} words (main tree: {len(s1['main']['root'].split())})" if lr else "–") + " |",
                 f"| 4 | Areas vs. review scores | finished | strongest signal at level {top}: η² rating {r4['by_level'][top]['rating']['eta2']:.3f} "
                 f"(random {r4['by_level'][top]['rating']['random_mean']:.3f}, p = {r4['by_level'][top]['rating']['p_value']:.3f}) |",
                 f"| 3 | k-means / Ward / keyword baselines | {s3['status']} | see the full report |",
                 f"| 5 | Clusters vs. NeurIPS primary areas + keywords | {s5['status']} | " +
                 (f"dendrogram purity: tree {s5['dendrogram_purity']['tree (main)']:.3f}" +
                  (f", Ward {s5['dendrogram_purity']['Ward']:.3f}" if 'Ward' in s5['dendrogram_purity'] else "") +
                  f", random {s5['dendrogram_purity']['random tree']:.3f}" if s5.get("rows") else "–") + " |", "",
                 "Full write-up with figures and tables: **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**",
                 "<!-- EXPERIMENTS_END -->"]
        s = s[:a] + "\n".join(lines) + s[b + len("<!-- EXPERIMENTS_END -->"):]
        open(readme, "w", encoding="utf-8").write(s)
        print("README.md: experiments block updated")
