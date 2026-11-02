"""
Figures, statistics and the generated README sections for the finished run.

    python scripts/make_figures.py

reads   results/UF_random_prompts_all_base_blossom.json                    (tree)
        results/eval_outputs/UF_random_prompts_all_base_blossom_eval.json  (post-hoc evaluation)
        data/neurips_all.csv                                               (official review scores)
        src/common_summary_generation/summarize.py                         (the summary prompt)
writes  docs/figures/*.svg (+ png/ at 3840x2160), docs/run_stats.json and the <!-- ..._START --> ... <!-- ..._END -->
        blocks of README.md

Every number and every text shown comes from these files - nothing is typed in by hand.
"""
import csv, difflib, json, math, os, re, statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
IMG = P("docs", "figures")
os.makedirs(os.path.join(IMG, "png"), exist_ok=True)

# ====================================================================== data
tree = json.load(open(P("results", "UF_random_prompts_all_base_blossom.json")))["levels"]
ev = json.load(open(P("results", "eval_outputs", "UF_random_prompts_all_base_blossom_eval.json")))["levels"]
by = {n["id"]: n for l in tree for n in l["nodes"]}
level_of = {n["id"]: k for k, l in enumerate(tree) for n in l["nodes"]}
L = len(tree) - 1                                  # root level
if L < 1:
    raise SystemExit("the tree has no merged levels yet - run the pipeline first")
root = tree[-1]["nodes"][0]
words = lambda n: len(str(n.get("prompt") or "").split())
num = lambda xs, f: (round(st.mean(v), 4) if (v := [x[f] for x in xs if isinstance(x.get(f), (int, float))]) else None)


def pct(sorted_vals, q):
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


# a proper tree for counting / drawing: every node hangs under ONE parent on the next level
# (its first recorded parent; a node reassigned to a pair can be listed by more than one parent)
tree_kids = defaultdict(list)
for k in range(L):
    nxt = {n["id"] for n in tree[k + 1]["nodes"]}
    listed_by = defaultdict(list)
    for n in tree[k + 1]["nodes"]:
        for c in n.get("children") or []:
            listed_by[c].append(n["id"])
    for n in tree[k]["nodes"]:
        par = [p for p in (n.get("parent") or []) if p in nxt] or listed_by.get(n["id"], [])
        if par:
            tree_kids[par[0]].append(n["id"])


def kids_of(i):
    return tree_kids.get(i, [])


papers_below = {}
for k in range(len(tree)):                         # bottom-up: a paper counts 1, a parent sums its children
    for n in tree[k]["nodes"]:
        ch = kids_of(n["id"]) if k else []
        papers_below[n["id"]] = sum(papers_below.get(c, 1) for c in ch) if ch else (1 if k == 0 else 0)

rows = []
for k, (l, le) in enumerate(zip(tree, ev)):
    ns = l["nodes"]
    exact = near = three = 0
    for n in (ns if k else []):
        kids = [str(by[c]["prompt"]) for c in n.get("children") or [] if c in by]
        three += len(kids) > 2
        p = str(n["prompt"])
        if p in kids:
            exact += 1
        elif kids and max(difflib.SequenceMatcher(None, p[:600], c[:600]).ratio() for c in kids) > 0.8:
            near += 1
    wl = sorted(words(n) for n in ns)
    rows.append({"level": k, "nodes": len(ns), "avg_words": round(st.mean(wl), 1), "median_words": pct(wl, 0.5),
                 "words_p10": pct(wl, 0.1), "words_p90": pct(wl, 0.9), "three_child_parents": three,
                 "exact_copies": exact, "near_copies": near,
                 "entail_1": num(ns, "entail_1") if k else None, "entail_2": num(ns, "entail_2") if k else None,
                 "faithfulness": num(le["nodes"], "faithfulness1") if k else None,
                 "informativeness": num(le["nodes"], "informativeness1") if k else None,
                 "spec_faithfulness": num(le["nodes"], "specificity_faithfulness") if k else None,
                 "spec_informativeness": num(le["nodes"], "specificity_informativeness") if k else None,
                 "papers_per_node": round(st.mean(papers_below[n["id"]] for n in ns), 1)})

# ---- official review scores
FIELDS = ["rating", "quality", "clarity", "significance", "originality"]
csv.field_size_limit(10 ** 9)
reviews = defaultdict(list)                        # field -> per-paper mean over its reviewers
for r in csv.DictReader(open(P("data", "neurips_all.csv"), encoding="utf-8", errors="replace")):
    try:
        if float(r.get("num_reviews") or 0) < 3:
            continue
    except ValueError:
        continue
    for f in FIELDS:
        v = []
        for j in range(1, 6):
            try:
                v.append(float((r.get(f"{f}_{j}") or "").strip()))
            except ValueError:
                pass
        if v:
            reviews[f].append(st.mean(v))
ratings = reviews["rating"]

# ---- the summary prompt, copied verbatim from the code
src_sum = open(P("src", "common_summary_generation", "summarize.py"), encoding="utf-8").read()
m = re.search(r'prompt14 = f"""\n(.*?)\n\s*"""', src_sum, re.S)
PROMPT = m.group(1).strip() if m else ""
m = re.search(r'system_prompt = "(.*?)"', src_sum)
SYSTEM = m.group(1) if m else ""


# ---- one real paper followed up to the root
def path_to_root(leaf):
    out, cur = [leaf], leaf
    while level_of[cur["id"]] < L:
        par = [p for p in cur.get("parent") or [] if p in by and level_of[p] > level_of[cur["id"]]]
        if not par:
            break
        cur = by[par[0]]; out.append(cur)
    return out
path = path_to_root(tree[0]["nodes"][0])

inner = [n for l in ev[1:] for n in l["nodes"]]
all_e2 = [n["entail_2"] for l in tree[1:] for n in l["nodes"] if isinstance(n.get("entail_2"), (int, float))]
stats = {"levels": rows, "papers": rows[0]["nodes"], "internal_nodes": sum(r["nodes"] for r in rows[1:]),
         "root_level": L, "root": root["prompt"],
         "overall_posthoc": {k: num(inner, f) for k, f in [("faithfulness", "faithfulness1"), ("informativeness", "informativeness1"),
                                                           ("spec_faithfulness", "specificity_faithfulness"),
                                                           ("spec_informativeness", "specificity_informativeness")]},
         "entail_2_all": round(st.mean(all_e2), 4) if all_e2 else None,
         "papers_with_ratings": len(ratings),
         "rating": {"min": round(min(ratings), 2), "median": round(st.median(ratings), 2), "max": round(max(ratings), 2)} if ratings else None}
json.dump(stats, open(P("docs", "run_stats.json"), "w"), indent=1)

# ====================================================================== style
BLUE, ORANGE = "#2a78d6", "#eb6834"                   # primary
RED, GREEN, PURPLE = "#e34948", "#008300", "#6250d6"  # secondary
BLUE_L = "#cfe0f6"
INK, INK2, GRID, BG = "#1a1a1a", "#5a5955", "#e8e7e2", "#ffffff"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "legend.fontsize": 13,
    "xtick.labelsize": 13.5, "ytick.labelsize": 13.5, "svg.fonttype": "path",
    "patch.edgecolor": INK, "patch.linewidth": 1.4,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.6,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False})
lv = list(range(1, L + 1))
LEVEL_AX = f"tree level (1 = first summaries, {L} = root)"


def save(fig, name, title, sub):                   # 16:9, vector SVG + 3840x2160 PNG
    fig.suptitle(title, x=0.015, y=0.975, ha="left", va="top", fontweight="bold", fontsize=24, color=INK)
    fig.text(0.015, 0.915, sub, ha="left", va="top", fontsize=15, color=INK2, style="italic")
    fig.tight_layout(rect=(0.005, 0.005, 0.995, 0.9))
    stem = name.rsplit(".", 1)[0]
    fig.savefig(os.path.join(IMG, stem + ".svg"))
    fig.savefig(os.path.join(IMG, "png", stem + ".png"), dpi=240)
    plt.close(fig)
    print("figure:", stem)


def panel(ax, letter, text):
    ax.set_title(f"({letter})  {text}", loc="left", fontsize=17, fontweight="bold", color=INK, pad=10)


def line(ax, xs, ys, color, label, marker="o", ls="-"):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if pts:
        ax.plot(*zip(*pts), color=color, lw=2.8, ls=ls, marker=marker, ms=9, mec=INK, mew=1.4, label=label, zorder=3)


# ====================================================================== Figure 1: overview (4 panels)
fig, axs = plt.subplots(2, 2, figsize=(16, 9))
ax = axs[0, 0]
ks = [r["level"] for r in rows]; ns = [r["nodes"] for r in rows]
bars = ax.bar(ks, ns, 0.66, color=[ORANGE if k == 0 else BLUE for k in ks], edgecolor=INK, lw=1.4)
for b, n in zip(bars, ns):
    ax.annotate(f"{n:,}", (b.get_x() + b.get_width() / 2, n), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=12.5, fontweight="bold")
ax.set_yscale("log"); ax.set_ylim(0.7, max(ns) * 4); ax.set_xticks(ks); ax.grid(axis="x", visible=False)
ax.set_xlabel("tree level (0 = papers)"); ax.set_ylabel("nodes (log scale)")
panel(ax, "a", "Nodes per level")

ax = axs[0, 1]
ax.fill_between(lv, [rows[k]["words_p10"] for k in lv], [rows[k]["words_p90"] for k in lv], color=BLUE_L, lw=0,
                label="10th–90th percentile")
line(ax, lv, [rows[k]["avg_words"] for k in lv], BLUE, "mean")
line(ax, lv, [rows[k]["median_words"] for k in lv], ORANGE, "median", marker="s", ls="--")
ax.set_xticks(lv); ax.set_ylim(0, max(rows[k]["words_p90"] for k in lv) * 1.4)
ax.set_xlabel(LEVEL_AX); ax.set_ylabel("words per summary"); ax.legend(loc="upper right", ncol=3)
panel(ax, "b", "Summary length per level")

ax = axs[1, 0]
line(ax, lv, [rows[k]["entail_1"] for k in lv], BLUE, "entail$_1$ (mean of the children)")
line(ax, lv, [rows[k]["entail_2"] for k in lv], ORANGE, "entail$_2$ (weaker child)", marker="s")
ax.axhline(0.4, color=RED, lw=1.2, ls=":")
ax.annotate("rewrite threshold 0.4", (lv[0], 0.4), xytext=(0, -18), textcoords="offset points", color=RED, fontsize=13)
ax.set_xticks(lv); ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_xlabel(LEVEL_AX); ax.set_ylabel("entailment (0–1)")
ax.legend(loc="upper center", ncol=2, fontsize=12)
panel(ax, "c", "In-tree entailment (Qwen2.5-3B)")

ax = axs[1, 1]
line(ax, lv, [rows[k]["faithfulness"] for k in lv], BLUE, "faithfulness")
line(ax, lv, [rows[k]["informativeness"] for k in lv], ORANGE, "informativeness", marker="s")
line(ax, lv, [rows[k]["spec_faithfulness"] for k in lv], PURPLE, "specificity: faithfulness", marker="^", ls="--")
line(ax, lv, [rows[k]["spec_informativeness"] for k in lv], GREEN, "specificity: informativeness", marker="D", ls="--")
ax.set_xticks(lv); ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_xlabel(LEVEL_AX); ax.set_ylabel("mean score (0–1)")
ax.legend(loc="upper center", ncol=2, fontsize=11.5, columnspacing=1.2)
panel(ax, "d", "Post-hoc evaluation (Qwen2.5-3B)")
save(fig, "overview.png", "Figure 1.  The tree at a glance",
     f"{rows[0]['nodes']:,} papers $\\rightarrow$ {L} merge levels $\\rightarrow$ one root; all values are measured on the finished run")

# ====================================================================== Figure 2: metric heat map
metrics = [("entail_1", "entail$_1$"), ("entail_2", "entail$_2$"), ("faithfulness", "faithfulness"),
           ("informativeness", "informativeness"), ("spec_faithfulness", "spec. faithfulness"),
           ("spec_informativeness", "spec. informativeness")]
cmap = LinearSegmentedColormap.from_list("orange_blue", [ORANGE, "#fbf3ec", BLUE])
fig, ax = plt.subplots(figsize=(16, 9))
grid = [[rows[k][m] if rows[k][m] is not None else float("nan") for k in lv] for m, _ in metrics]
im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for a_, (m, _) in enumerate(metrics):
    for b_, k in enumerate(lv):
        v = rows[k][m]
        ax.text(b_, a_, "–" if v is None else f"{v:.2f}", ha="center", va="center", fontsize=14, fontweight="bold",
                color="white" if v is not None and (v > 0.82 or v < 0.18) else INK)
ax.set_xticks(range(len(lv)), [str(k) for k in lv]); ax.set_yticks(range(len(metrics)), [lab for _, lab in metrics])
ax.set_xlabel(LEVEL_AX); ax.grid(False)
for q in range(1, len(lv)):
    ax.axvline(q - 0.5, color="white", lw=3)
for q in range(1, len(metrics)):
    ax.axhline(q - 0.5, color="white", lw=3)
for s in ax.spines.values():
    s.set_visible(True); s.set_color(INK); s.set_linewidth(2)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015); cb.outline.set_visible(False); cb.set_label("mean score")
save(fig, "metrics_heatmap.png", "Figure 2.  Every LLM metric at every level",
     "Mean per level; orange = low, blue = high (for the two specificity scores, lower means more specific)")

# ====================================================================== Figure 6: review scores
if ratings:
    fig, axs = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axs[0]
    ax.hist(ratings, bins=[x / 4 for x in range(4, 26)], color=BLUE, edgecolor=INK, lw=1.2)
    med = st.median(ratings)
    ax.axvline(med, color=ORANGE, lw=1.8, ls="--")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.annotate(f"median {med:.2f}", (med, ax.get_ylim()[1] * 0.95), xytext=(-6, 0), textcoords="offset points", ha="right",
                va="top", color=ORANGE, fontsize=14, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none"))
    ax.set_xlabel("mean reviewer rating of a paper"); ax.set_ylabel("papers"); ax.grid(axis="x", visible=False)
    panel(ax, "a", f"Overall rating ({len(ratings):,} papers)")
    ax = axs[1]
    dims = [f for f in FIELDS[1:] if reviews[f]]
    if dims:
        vp = ax.violinplot([reviews[f] for f in dims], showmedians=True, widths=0.75)
        for body, c in zip(vp["bodies"], [BLUE, ORANGE, PURPLE, GREEN]):
            body.set_facecolor(c); body.set_edgecolor(INK); body.set_linewidth(1.4); body.set_alpha(0.8)
        for part in ("cbars", "cmins", "cmaxes", "cmedians"):
            vp[part].set_color(INK); vp[part].set_linewidth(1.6)
        ax.set_xticks(range(1, len(dims) + 1), dims)
    ax.set_ylabel("mean reviewer score of a paper"); ax.grid(axis="x", visible=False)
    panel(ax, "b", "Review dimensions")
    save(fig, "review_scores.png", "Figure 3.  Official NeurIPS review scores behind the viewer colours",
         "Mean over each paper's reviewers; in the viewer every internal node shows the average of its papers")

# ====================================================================== generated README sections
def f2(v):
    return "–" if v is None else f"{v:.2f}"


tab = ["| Level | Nodes | Papers / node | Words (mean) | entail₁ | entail₂ | Faithful. | Informat. | Spec. faithful. | Spec. informat. | Near / exact copies |",
       "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for r in rows:
    k = r["level"]
    name = "**0** (papers)" if k == 0 else (f"**{k}** (root)" if k == L else f"**{k}**")
    cp = "–" if k == 0 else f"{r['near_copies']} / {r['exact_copies']}"
    tab.append(f"| {name} | {r['nodes']:,} | {r['papers_per_node']:,} | {r['avg_words']:.1f} | {f2(r['entail_1'])} | "
               f"{f2(r['entail_2'])} | {f2(r['faithfulness'])} | {f2(r['informativeness'])} | {f2(r['spec_faithfulness'])} | "
               f"{f2(r['spec_informativeness'])} | {cp} |")
o = stats["overall_posthoc"]
tab.append(f"| **all summaries** | **{stats['internal_nodes']:,}** | | | | **{f2(stats['entail_2_all'])}** | "
           f"**{f2(o['faithfulness'])}** | **{f2(o['informativeness'])}** | **{f2(o['spec_faithfulness'])}** | "
           f"**{f2(o['spec_informativeness'])}** | **{sum(r['near_copies'] for r in rows)} / {sum(r['exact_copies'] for r in rows)}** |")

below = tree[-2]["nodes"]
clean = lambda t: " ".join(str(t).split()).replace("|", "/")
blocks = {
    "STATS": "**Per-level results** (also in `docs/run_stats.json`)\n\n" + "\n".join(tab) +
             f"\n\n**Root summary** (level {L}, all {rows[0]['nodes']:,} papers):\n\n> {clean(root['prompt'])}\n\n"
             f"**The {len(below)} summaries directly below the root** (level {L - 1}):\n\n" +
             "\n>\n".join(f"> *({papers_below[n['id']]:,} papers)* {clean(n['prompt'])}" for n in below),
    "PROMPT": (f"**System prompt**\n\n```text\n{SYSTEM}\n```\n\n**User prompt** - `{{story1}}` and `{{story2}}` are the texts "
               f"of the two children:\n\n```text\n{PROMPT}\n```") if PROMPT else "*(prompt not found in summarize.py)*",
    "PATH": "One real paper followed from its leaf to the root (each row is the node's own text):\n\n"
            "| Level | Papers below | Text |\n|---:|---:|---|\n" +
            "\n".join(f"| {level_of[n['id']]} | {papers_below[n['id']]:,} | "
                      f"{clean(n['prompt'])[:420]}{'…' if len(clean(n['prompt'])) > 420 else ''} |" for n in path),
    "REVIEWS": (f"**{len(ratings):,}** papers · mean rating min **{min(ratings):.2f}**, median **{st.median(ratings):.2f}**, "
                f"max **{max(ratings):.2f}** · {sum(len(reviews[f]) > 0 for f in FIELDS)} review dimensions") if ratings else "",
}
readme = P("README.md")
if os.path.exists(readme):
    s = open(readme, encoding="utf-8").read()
    for key, body in blocks.items():
        a, b = s.find(f"<!-- {key}_START"), s.find(f"<!-- {key}_END -->")
        if a != -1 and b != -1:
            s = (s[:a] + f"<!-- {key}_START (generated by scripts/make_figures.py - do not edit by hand) -->\n" + body +
                 f"\n<!-- {key}_END -->" + s[b + len(f"<!-- {key}_END -->"):])
    open(readme, "w", encoding="utf-8").write(s)
    print("README.md: generated sections updated")
print("stats: docs/run_stats.json")
