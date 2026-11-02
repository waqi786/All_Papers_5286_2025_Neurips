"""
Illustrated README diagrams (16:9, vector SVG + 3840x2160 PNG).

    python scripts/make_diagrams.py

Numbers shown in the diagrams (papers, levels, nodes per level, summaries) are read from
results/UF_random_prompts_all_base_blossom.json - nothing is typed in by hand.
writes docs/diagrams/<name>.svg and docs/diagrams/png/<name>.png
"""
import json, math, os, statistics as st, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "diagrams")
os.makedirs(os.path.join(OUT, "png"), exist_ok=True)

# ----------------------------------------------------------------- real numbers from the tree
tree = json.load(open(os.path.join(ROOT, "results", "UF_random_prompts_all_base_blossom.json")))["levels"]
L = len(tree) - 1
COUNTS = [len(l["nodes"]) for l in tree]
N_PAPERS, N_SUM = COUNTS[0], sum(COUNTS[1:])
level_of = {n["id"]: k for k, l in enumerate(tree) for n in l["nodes"]}
tree_kids = defaultdict(list)                       # one parent per node (see make_figures.py)
for k in range(L):
    nxt = {n["id"] for n in tree[k + 1]["nodes"]}
    listed = defaultdict(list)
    for n in tree[k + 1]["nodes"]:
        for c in n.get("children") or []:
            listed[c].append(n["id"])
    for n in tree[k]["nodes"]:
        par = [p for p in (n.get("parent") or []) if p in nxt] or listed.get(n["id"], [])
        if par:
            tree_kids[par[0]].append(n["id"])
papers_below = {}
for k in range(L + 1):
    for n in tree[k]["nodes"]:
        ch = tree_kids.get(n["id"], []) if k else []
        papers_below[n["id"]] = sum(papers_below.get(c, 1) for c in ch) if ch else (1 if k == 0 else 0)
root_id = tree[-1]["nodes"][0]["id"]

# ----------------------------------------------------------------- style
BLUE, ORANGE, RED, GREEN, PURPLE = "#2a78d6", "#eb6834", "#e34948", "#008300", "#6250d6"
TINT = {BLUE: "#e7f0fb", ORANGE: "#fdebe2", RED: "#fce8e8", GREEN: "#e3f2e3", PURPLE: "#ecebfb"}
INK, INK2, BG = "#111111", "#4a4a4a", "#ffffff"
BROWN, LEAF = "#8a5a2b", "#3d9a3d"
LW = 2.6                                            # outline width (points)
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path", "figure.facecolor": BG})

CHECK = []                                          # (text artist, container box) for the overlap check


def canvas(title, subtitle):
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1920); ax.set_ylim(1080, 0); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1920, 1080, fc=BG, ec="none", zorder=-10))
    ax.add_patch(Rectangle((0, 0), 18, 1080, fc=BLUE, ec="none")); ax.add_patch(Rectangle((0, 540), 18, 540, fc=ORANGE, ec="none"))
    T(ax, 60, 62, title, 30, bold=True, ha="left")
    T(ax, 62, 112, subtitle, 16, color=INK2, ha="left", italic=True)
    return fig, ax


def T(ax, x, y, s, size, bold=False, color=INK, ha="center", va="center", italic=False, box=None, z=6):
    t = ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", color=color, ha=ha, va=va,
                style="italic" if italic else "normal", zorder=z)
    CHECK.append((t, box))
    return t


def rbox(ax, x, y, w, h, fc=BG, ec=INK, lw=LW, r=22, z=2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(ax, pts, color=INK, lw=3.4, z=1, label=None, lpos=None, lsize=14, lcolor=None):
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=color, lw=lw, solid_capstyle="round", zorder=z)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=30, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=z))
    if label:
        x, y = lpos
        t = T(ax, x, y, label, lsize, bold=True, color=lcolor or color, z=7)
        t.set_bbox(dict(boxstyle="round,pad=0.3", fc=BG, ec="none"))


def badge(ax, x, y, n, color):
    ax.add_patch(Circle((x, y), 24, fc=color, ec=INK, lw=LW, zorder=8))
    T(ax, x, y + 1, str(n), 15, bold=True, color="white", z=9)


def card(ax, x, y, w, h, color, title, lines, icon=None, num=None, isize=118):
    rbox(ax, x, y, w, h, fc=TINT[color])
    ax.add_patch(FancyBboxPatch((x, y), w, 16, boxstyle="round,pad=0,rounding_size=8", fc=color, ec="none", zorder=3))
    box = (x + 8, y + 8, x + w - 8, y + h - 8)
    tx = x + 28
    if icon:
        cx, cy = x + 28 + isize / 2, y + h / 2 + 8
        ax.add_patch(Circle((cx, cy), isize / 2 + 6, fc=BG, ec=INK, lw=LW, zorder=3))
        icon(ax, cx, cy, isize * 0.78)
        tx = x + 28 + isize + 26
    y0 = y + h / 2 + 8 - (46 + 38 * (len(lines) - 1)) / 2 - 24      # block centred vertically
    T(ax, tx, y0, title, 19, bold=True, ha="left", box=box)
    for i, s in enumerate(lines):
        T(ax, tx, y0 + 48 + i * 38, s, 15, color=INK2, ha="left", box=box)
    if num is not None:
        badge(ax, x + w - 6, y + 6, num, color)


# ----------------------------------------------------------------- icons (cx, cy, size s)
def i_tree(ax, cx, cy, s, colors=(BLUE, ORANGE, GREEN, PURPLE)):
    k = s / 100
    ax.add_patch(Polygon([(cx - 7 * k, cy + 48 * k), (cx + 7 * k, cy + 48 * k), (cx + 5 * k, cy + 5 * k), (cx - 5 * k, cy + 5 * k)],
                         fc=BROWN, ec=INK, lw=LW * 0.8, zorder=5))
    for (dx, dy, r, c) in [(-22, -6, 21, colors[0]), (22, -6, 21, colors[1]), (0, -28, 26, colors[2]), (-4, 8, 15, colors[3])]:
        ax.add_patch(Circle((cx + dx * k, cy + dy * k), r * k, fc=c, ec=INK, lw=LW * 0.8, zorder=6))
    for (dx, dy) in [(-30, -14), (16, -38), (28, 2), (-8, -40), (8, -14)]:
        ax.add_patch(Circle((cx + dx * k, cy + dy * k), 3.2 * k, fc="white", ec=INK, lw=0.8, zorder=7))


def i_paper(ax, cx, cy, s, color=BLUE, z=5):
    k = s / 100; w, h, f = 52 * k, 66 * k, 15 * k
    x0, y0 = cx - w / 2, cy - h / 2
    ax.add_patch(Polygon([(x0, y0), (x0 + w - f, y0), (x0 + w, y0 + f), (x0 + w, y0 + h), (x0, y0 + h)], fc="white", ec=INK, lw=LW * 0.8, zorder=z))
    ax.add_patch(Polygon([(x0 + w - f, y0), (x0 + w - f, y0 + f), (x0 + w, y0 + f)], fc="#dddddd", ec=INK, lw=LW * 0.6, zorder=z + 0.1))
    ax.add_patch(Rectangle((x0 + 8 * k, y0 + 12 * k), 24 * k, 8 * k, fc=color, ec="none", zorder=z + 0.2))
    for j in range(4):
        ax.plot([x0 + 8 * k, x0 + w - 8 * k - (12 * k if j == 3 else 0)], [y0 + (30 + 9 * j) * k] * 2, color="#9a9a9a", lw=1.6, zorder=z + 0.2)


def i_papers(ax, cx, cy, s):
    for j, c in enumerate([PURPLE, ORANGE, BLUE]):
        i_paper(ax, cx - 12 * s / 100 + j * 12 * s / 100, cy - 10 * s / 100 + j * 10 * s / 100, s * 0.92, c, z=5 + j)


def i_graph(ax, cx, cy, s):
    k = s / 100
    P = [(-34, -22), (0, -36), (34, -18), (-30, 22), (6, 8), (32, 30), (-4, 38)]
    E = [(0, 1), (1, 2), (0, 4), (1, 4), (2, 4), (3, 4), (4, 5), (3, 6), (4, 6), (5, 6), (2, 5)]
    for a, b in E:
        ax.plot([cx + P[a][0] * k, cx + P[b][0] * k], [cy + P[a][1] * k, cy + P[b][1] * k], color=INK, lw=1.8, zorder=5)
    for j, (dx, dy) in enumerate(P):
        ax.add_patch(Circle((cx + dx * k, cy + dy * k), 9 * k, fc=[BLUE, ORANGE, PURPLE][j % 3], ec=INK, lw=LW * 0.7, zorder=6))


def i_match(ax, cx, cy, s):
    k = s / 100
    for (dx, dy, c) in [(-22, -24, BLUE), (22, -24, BLUE), (-22, 24, ORANGE), (22, 24, ORANGE)]:
        pass
    for row, c in [(-22, BLUE), (22, ORANGE)]:
        ax.add_patch(FancyBboxPatch((cx - 40 * k, cy + row * k - 14 * k), 80 * k, 28 * k, boxstyle=f"round,pad=0,rounding_size={14 * k}",
                                    fc=TINT[c], ec=INK, lw=LW * 0.6, ls=(0, (3, 2)), zorder=5))
        ax.plot([cx - 22 * k, cx + 22 * k], [cy + row * k] * 2, color=c, lw=4.5, zorder=6)
        for dx in (-22, 22):
            ax.add_patch(Circle((cx + dx * k, cy + row * k), 10 * k, fc=c, ec=INK, lw=LW * 0.7, zorder=7))


def i_chip(ax, cx, cy, s, label="7B", color=ORANGE):
    k = s / 100; w = 62 * k
    for j in range(4):
        o = -21 * k + j * 14 * k
        for (x0, y0, x1, y1) in [(cx + o, cy - w / 2, cx + o, cy - w / 2 - 11 * k), (cx + o, cy + w / 2, cx + o, cy + w / 2 + 11 * k),
                                 (cx - w / 2, cy + o, cx - w / 2 - 11 * k, cy + o), (cx + w / 2, cy + o, cx + w / 2 + 11 * k, cy + o)]:
            ax.plot([x0, x1], [y0, y1], color=INK, lw=2.4, solid_capstyle="round", zorder=5)
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - w / 2), w, w, boxstyle=f"round,pad=0,rounding_size={9 * k}", fc=color, ec=INK, lw=LW, zorder=6))
    T(ax, cx, cy + 1, label, 15 * s / 100, bold=True, color="white", z=7)


def i_judge(ax, cx, cy, s):
    k = s / 100
    ax.add_patch(FancyBboxPatch((cx - 32 * k, cy - 38 * k), 64 * k, 80 * k, boxstyle=f"round,pad=0,rounding_size={8 * k}", fc="white", ec=INK, lw=LW * 0.8, zorder=5))
    ax.add_patch(FancyBboxPatch((cx - 14 * k, cy - 46 * k), 28 * k, 14 * k, boxstyle=f"round,pad=0,rounding_size={4 * k}", fc=PURPLE, ec=INK, lw=LW * 0.7, zorder=6))
    for j, c in enumerate([GREEN, GREEN, RED]):
        y = cy - 16 * k + j * 22 * k
        if c == GREEN:
            ax.plot([cx - 22 * k, cx - 16 * k, cx - 6 * k], [y, y + 6 * k, y - 6 * k], color=GREEN, lw=3.4, zorder=6, solid_capstyle="round")
        else:
            ax.plot([cx - 21 * k, cx - 9 * k], [y - 6 * k, y + 6 * k], color=RED, lw=3.4, zorder=6, solid_capstyle="round")
            ax.plot([cx - 21 * k, cx - 9 * k], [y + 6 * k, y - 6 * k], color=RED, lw=3.4, zorder=6, solid_capstyle="round")
        ax.plot([cx + 2 * k, cx + 22 * k], [y, y], color="#9a9a9a", lw=2, zorder=6)


def i_gauge(ax, cx, cy, s):
    k = s / 100; r = 44 * k
    for a0, a1, c in [(120, 180, RED), (60, 120, ORANGE), (0, 60, GREEN)]:
        ax.add_patch(Wedge((cx, cy + 14 * k), r, a0, a1, width=16 * k, fc=c, ec=INK, lw=LW * 0.6, zorder=5))
    a = math.radians(40)
    ax.plot([cx, cx + 34 * k * math.cos(a)], [cy + 14 * k, cy + 14 * k - 34 * k * math.sin(a)], color=INK, lw=3.6, zorder=6, solid_capstyle="round")
    ax.add_patch(Circle((cx, cy + 14 * k), 6 * k, fc=INK, ec=INK, zorder=7))


def i_browser(ax, cx, cy, s):
    k = s / 100; w, h = 84 * k, 64 * k
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={7 * k}", fc="white", ec=INK, lw=LW * 0.8, zorder=5))
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, 13 * k, fc="#e9e9e9", ec=INK, lw=LW * 0.6, zorder=5.1))
    for j, c in enumerate([RED, ORANGE, GREEN]):
        ax.add_patch(Circle((cx - w / 2 + (9 + 9 * j) * k, cy - h / 2 + 6.5 * k), 3 * k, fc=c, ec="none", zorder=5.2))
    P = [(0, -12), (-20, 4), (20, 4), (-30, 20), (-10, 20), (10, 20), (30, 20)]
    for a, b in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
        ax.plot([cx + P[a][0] * k, cx + P[b][0] * k], [cy + P[a][1] * k, cy + P[b][1] * k], color=INK, lw=1.4, zorder=5.3)
    for j, (dx, dy) in enumerate(P):
        ax.add_patch(Circle((cx + dx * k, cy + dy * k), 5 * k, fc=[INK, BLUE, ORANGE, GREEN, RED, PURPLE, BLUE][j], ec=INK, lw=0.8, zorder=5.4))


def i_chart(ax, cx, cy, s):
    k = s / 100
    for j, (hh, c) in enumerate([(28, ORANGE), (48, BLUE), (38, PURPLE), (62, GREEN)]):
        ax.add_patch(Rectangle((cx - 38 * k + j * 20 * k, cy + 34 * k - hh * k), 15 * k, hh * k, fc=c, ec=INK, lw=LW * 0.6, zorder=5))
    ax.plot([cx - 44 * k, cx + 44 * k], [cy + 34 * k] * 2, color=INK, lw=2.6, zorder=6)


def i_gpu(ax, cx, cy, s):
    k = s / 100
    ax.add_patch(FancyBboxPatch((cx - 46 * k, cy - 26 * k), 92 * k, 52 * k, boxstyle=f"round,pad=0,rounding_size={6 * k}", fc="#d9d9d9", ec=INK, lw=LW * 0.8, zorder=5))
    for dx in (-21, 21):
        ax.add_patch(Circle((cx + dx * k, cy), 17 * k, fc=INK2, ec=INK, lw=LW * 0.6, zorder=6))
        for a in range(0, 360, 60):
            ax.add_patch(Wedge((cx + dx * k, cy), 15 * k, a, a + 30, fc="#cfcfcf", ec="none", zorder=6.1))
    for j in range(6):
        ax.add_patch(Rectangle((cx - 36 * k + j * 13 * k, cy + 26 * k), 8 * k, 9 * k, fc=ORANGE, ec=INK, lw=0.8, zorder=5))


def i_clock(ax, cx, cy, s):
    k = s / 100
    ax.add_patch(Circle((cx, cy), 40 * k, fc="white", ec=INK, lw=LW, zorder=5))
    ax.add_patch(Wedge((cx, cy), 40 * k, 0, 90, fc=TINT[BLUE], ec="none", zorder=5.1))
    for a in range(0, 360, 30):
        r = math.radians(a)
        ax.plot([cx + 33 * k * math.cos(r), cx + 38 * k * math.cos(r)], [cy + 33 * k * math.sin(r), cy + 38 * k * math.sin(r)], color=INK, lw=1.6, zorder=5.2)
    ax.plot([cx, cx], [cy, cy - 28 * k], color=INK, lw=3.4, zorder=6, solid_capstyle="round")
    ax.plot([cx, cx + 22 * k], [cy, cy], color=BLUE, lw=3.4, zorder=6, solid_capstyle="round")
    ax.add_patch(Circle((cx, cy), 4 * k, fc=INK, zorder=7))


def i_save(ax, cx, cy, s, color=BLUE):
    k = s / 100; w = 70 * k
    ax.add_patch(Polygon([(cx - w / 2, cy - w / 2), (cx + w / 2 - 12 * k, cy - w / 2), (cx + w / 2, cy - w / 2 + 12 * k), (cx + w / 2, cy + w / 2), (cx - w / 2, cy + w / 2)],
                         fc=color, ec=INK, lw=LW * 0.8, zorder=5))
    ax.add_patch(Rectangle((cx - 20 * k, cy - w / 2), 36 * k, 22 * k, fc="white", ec=INK, lw=LW * 0.6, zorder=5.1))
    ax.add_patch(Rectangle((cx - 24 * k, cy + 4 * k), 48 * k, 31 * k, fc="white", ec=INK, lw=LW * 0.6, zorder=5.1))


def i_user(ax, cx, cy, s, color=BLUE):
    k = s / 100
    ax.add_patch(Wedge((cx, cy + 44 * k), 40 * k, 180, 360, fc=color, ec=INK, lw=LW * 0.8, zorder=5))
    ax.add_patch(Circle((cx, cy - 14 * k), 21 * k, fc="#f2c9a5", ec=INK, lw=LW * 0.8, zorder=6))


def i_terminal(ax, cx, cy, s):
    k = s / 100; w, h = 84 * k, 62 * k
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={7 * k}", fc="#1f2430", ec=INK, lw=LW * 0.8, zorder=5))
    ax.plot([cx - 30 * k, cx - 16 * k, cx - 30 * k], [cy - 14 * k, cy - 4 * k, cy + 6 * k], color=GREEN, lw=3.2, zorder=6, solid_capstyle="round")
    ax.plot([cx - 10 * k, cx + 14 * k], [cy + 8 * k] * 2, color="white", lw=3.2, zorder=6, solid_capstyle="round")


def i_loop(ax, cx, cy, s):
    k = s / 100
    ax.add_patch(Wedge((cx, cy), 36 * k, 40, 330, width=11 * k, fc=ORANGE, ec=INK, lw=LW * 0.7, zorder=5))
    a = math.radians(40)
    x, y = cx + 30.5 * k * math.cos(a), cy - 30.5 * k * math.sin(a)
    ax.add_patch(Polygon([(x - 13 * k, y - 4 * k), (x + 11 * k, y - 4 * k), (x - 1 * k, y + 15 * k)], fc=ORANGE, ec=INK, lw=LW * 0.7, zorder=6))


# ----------------------------------------------------------------- checks + save
def finish(fig, ax, name):
    fig.canvas.draw()
    inv = ax.transData.inverted()
    boxes, bad = [], []
    for t, box in CHECK:
        bb = t.get_window_extent()
        (x0, y1), (x1, y0) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
        if x0 < 2 or x1 > 1918 or y0 < 2 or y1 > 1078:
            bad.append(f"outside the canvas: {t.get_text()!r}")
        if box and (x0 < box[0] or x1 > box[2] or y0 < box[1] or y1 > box[3]):
            bad.append(f"outside its card: {t.get_text()!r} ({x1 - box[2]:.0f} px too wide)")
        boxes.append((x0, y0, x1, y1, t.get_text()))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a[0] < b[2] - 1 and b[0] < a[2] - 1 and a[1] < b[3] - 1 and b[1] < a[3] - 1:
                bad.append(f"overlapping text: {a[4]!r} / {b[4]!r}")
    fig.savefig(os.path.join(OUT, name + ".svg"))
    fig.savefig(os.path.join(OUT, "png", name + ".png"), dpi=240)          # 3840 x 2160
    plt.close(fig)
    CHECK.clear()
    print(f"diagram: {name}.svg + png/{name}.png" + ("" if not bad else "   PROBLEMS:\n   " + "\n   ".join(bad)))
    return not bad


ok = True

# ================================================================= 1) hero banner (the real top of the tree)
fig, ax = canvas("", "")
CHECK.clear()
for p in list(ax.patches)[1:]:
    p.remove()
ax.add_patch(Rectangle((0, 0), 1920, 22, fc=BLUE, ec="none")); ax.add_patch(Rectangle((960, 0), 960, 22, fc=ORANGE, ec="none"))
ax.add_patch(Rectangle((0, 1058), 1920, 22, fc=ORANGE, ec="none")); ax.add_patch(Rectangle((960, 1058), 960, 22, fc=BLUE, ec="none"))
i_tree(ax, 150, 190, 170)
T(ax, 270, 165, "NeurIPS Paper Tree", 46, bold=True, ha="left")
T(ax, 272, 236, "Every NeurIPS paper with at least three reviews, organised bottom-up", 19, color=INK2, ha="left", italic=True)
facts = [(f"{N_PAPERS:,}", "papers", BLUE), (f"{L}", "merge levels", ORANGE), (f"{N_SUM:,}", "LLM summaries", PURPLE), ("0", "paid API calls", GREEN)]
for j, (v, lab, c) in enumerate(facts):
    x, y = 70 + j * 215, 330
    rbox(ax, x, y, 200, 150, fc=TINT[c], r=20)
    T(ax, x + 100, y + 62, v, 28, bold=True, color=c, box=(x + 6, y, x + 194, y + 150))
    T(ax, x + 100, y + 115, lab, 13, color=INK2, box=(x + 6, y, x + 194, y + 150))
steps = [("Blossom matching", i_match, BLUE), ("Qwen2.5-7B summaries", lambda a, x, y, s: i_chip(a, x, y, s, "7B", ORANGE), ORANGE),
         ("Qwen2.5-3B evaluation", lambda a, x, y, s: i_chip(a, x, y, s, "3B", PURPLE), PURPLE), ("Interactive viewer", i_browser, GREEN)]
for j, (lab, ic, c) in enumerate(steps):
    y = 560 + j * 112
    ax.add_patch(Circle((112, y + 40), 44, fc=BG, ec=INK, lw=LW, zorder=3)); ic(ax, 112, y + 40, 66)
    T(ax, 180, y + 40, lab, 20, bold=True, ha="left")
    if j < 3:
        ax.plot([112, 112], [y + 84, y + 108], color=INK, lw=3, zorder=1)
# the real top of the tree, as a fan
depth = min(L, 6)
keep, frontier = set(), [root_id]
for _ in range(depth + 1):
    keep.update(frontier); frontier = [c for i in frontier for c in tree_kids.get(i, [])]
kids = {i: [c for c in tree_kids.get(i, []) if c in keep] for i in keep}
leaves, stack = [], [root_id]
while stack:
    i = stack.pop()
    if kids[i]:
        stack.extend(reversed(kids[i]))
    else:
        leaves.append(i)
ang = {i: math.pi * (0.04 + 0.92 * (1 - (t + 0.5) / len(leaves))) for t, i in enumerate(leaves)}
for k in range(L - depth, L + 1):
    for n in tree[k]["nodes"]:
        if n["id"] in keep and n["id"] not in ang:
            ang[n["id"]] = st.mean(ang[c] for c in kids[n["id"]])
CX, CY, RR = 1390, 930, 470
rad = lambda i: RR * (L - level_of[i]) / depth
pal = [BLUE, ORANGE, PURPLE, GREEN, RED]
col = {root_id: INK}
for t, c in enumerate(kids[root_id]):
    todo = [c]
    while todo:
        j = todo.pop(); col[j] = pal[t % len(pal)]; todo += kids[j]
for i in keep:
    r0 = rad(i)
    for c in kids[i]:
        a0, a1 = ang[i], ang[c]
        arc = [a0 + (a1 - a0) * q / 30 for q in range(31)]
        ax.plot([CX + r0 * math.cos(a) for a in arc], [CY - r0 * math.sin(a) for a in arc], color=col[c], lw=2.0, zorder=2)
        ax.plot([CX + r0 * math.cos(a1), CX + rad(c) * math.cos(a1)], [CY - r0 * math.sin(a1), CY - rad(c) * math.sin(a1)], color=col[c], lw=2.0, zorder=2)
mx = max(papers_below[i] for i in keep)
for i in keep:
    r = 5 + 26 * (papers_below[i] / mx) ** 0.55
    ax.add_patch(Circle((CX + rad(i) * math.cos(ang[i]), CY - rad(i) * math.sin(ang[i])), r, fc=col[i], ec=INK, lw=1.6, zorder=4))
T(ax, CX, CY + 72, f"the real top {depth} levels of the tree  ·  dot size = papers below", 14, color=INK2, italic=True)
ok &= finish(fig, ax, "banner")

# ================================================================= 2) pipeline
fig, ax = canvas("How the tree is built", f"{N_PAPERS:,} papers are merged pair by pair until one root summary remains - the loop runs once per level")
W, H, X = 540, 232, [70, 690, 1310]
Y = [165, 480, 800]
card(ax, X[0], Y[0], W, H, BLUE, "NeurIPS papers", [f"{N_PAPERS:,} papers, ≥ 3 reviews", "text = title + abstract"], i_papers, 1)
card(ax, X[1], Y[0], W, H, PURPLE, "Similarity graph", ["all-mpnet-base-v2 vectors", "Top-30 neighbours per node"], i_graph, 2)
card(ax, X[2], Y[0], W, H, BLUE, "Blossom matching", ["maximum-weight pairs", "odd node joins its best pair"], i_match, 3)
card(ax, X[2], Y[1], W, H, ORANGE, "Common summary", ["Qwen2.5-7B on vLLM", "same prompt at every level"], lambda a, x, y, s: i_chip(a, x, y, s, "7B", ORANGE), 4)
card(ax, X[1], Y[1], W, H, PURPLE, "LLM judge", ["Qwen2.5-3B on vLLM", "weak ones rewritten once"], i_judge, 5)
# decision diamond
dx, dy = X[0] + W / 2, Y[1] + H / 2
ax.add_patch(Polygon([(dx, dy - 112), (dx + 175, dy), (dx, dy + 112), (dx - 175, dy)], fc=TINT[GREEN], ec=INK, lw=LW, zorder=2))
T(ax, dx, dy - 18, "one node", 18, bold=True); T(ax, dx, dy + 18, "left?", 18, bold=True)
badge(ax, dx + 120, dy - 82, 6, GREEN)
card(ax, X[0], Y[2], W, H - 12, GREEN, "Root", [f"{L} levels · {N_SUM:,} summaries", "one summary of all papers"], i_tree, 7)
card(ax, X[1], Y[2], W, H - 12, PURPLE, "Post-hoc evaluation", ["faithfulness, specificity,", "informativeness (3B)"], i_gauge, 8)
card(ax, X[2], Y[2], W, H - 12, BLUE, "Viewer & figures", ["real NeurIPS review colours", "README figures + tables"], i_browser, 9)
arrow(ax, [(X[0] + W, Y[0] + H / 2), (X[1] - 6, Y[0] + H / 2)])
arrow(ax, [(X[1] + W, Y[0] + H / 2), (X[2] - 6, Y[0] + H / 2)])
arrow(ax, [(X[2] + W / 2, Y[0] + H), (X[2] + W / 2, Y[1] - 6)])
arrow(ax, [(X[2], Y[1] + H / 2), (X[1] + W + 6, Y[1] + H / 2)])
arrow(ax, [(X[1], Y[1] + H / 2), (dx + 175 + 6, dy)])
arrow(ax, [(dx - 175, dy), (30 + 10, dy), (30 + 10, Y[0] + H + 36), (X[1] + 120, Y[0] + H + 36), (X[1] + 120, Y[0] + H + 6)],
      color=ORANGE, label="no → next level", lpos=(X[0] + 300, Y[0] + H + 36), lsize=15)
arrow(ax, [(dx, dy + 112), (dx, Y[2] - 6)], color=GREEN, label="yes", lpos=(dx + 44, (dy + 112 + Y[2]) / 2), lsize=15)
arrow(ax, [(X[0] + W, Y[2] + (H - 12) / 2), (X[1] - 6, Y[2] + (H - 12) / 2)])
arrow(ax, [(X[1] + W, Y[2] + (H - 12) / 2), (X[2] - 6, Y[2] + (H - 12) / 2)])
ok &= finish(fig, ax, "pipeline")

# ================================================================= 3) the tree, level by level (real counts)
fig, ax = canvas(f"From {N_PAPERS:,} papers to one root", "Every level pairs the nodes of the level below - the counts are read from the finished tree")
meaning = {0: "individual papers", 1: "pairs of closely related papers", 2: "small topic clusters", 3: "sub-areas",
           max(4, L // 2): "research areas", max(5, L - 3): "broad themes", L: "the whole collection"}
rows = L + 1
top, bot = 170, 1030
hh = (bot - top) / rows
mxw = 980
for k in range(rows):
    y = bot - (k + 1) * hh
    n = COUNTS[k]
    w = 120 + (mxw - 120) * math.log(n) / math.log(COUNTS[0]) if n > 1 else 120
    f = k / L
    c = ORANGE if k == 0 else (BLUE if k < L else GREEN)
    xc = 820
    rbox(ax, xc - w / 2, y + 7, w, hh - 14, fc=c, r=min(18, (hh - 14) / 2), lw=2.2)
    T(ax, xc, y + hh / 2, f"{n:,}", 17, bold=True, color="white")
    T(ax, 120, y + hh / 2, "root" if k == L else ("papers" if k == 0 else f"level {k}"), 17, bold=(k in (0, L)), ha="left")
    if k in meaning:
        T(ax, xc + mxw / 2 + 50, y + hh / 2, meaning[k], 16, color=INK2, ha="left", italic=True)
        ax.plot([xc + w / 2 + 12, xc + mxw / 2 + 38], [y + hh / 2] * 2, color="#b5b5b5", lw=1.6, ls=(0, (2, 3)), zorder=1)
i_tree(ax, 1720, 330, 260)
T(ax, 1720, 520, f"{sum(COUNTS):,} nodes in total", 17, bold=True)
ok &= finish(fig, ax, "tree_levels")

# ================================================================= 4) one level = saved stages (resume)
fig, ax = canvas("One level, five saved steps", "The tree file stores the level and the step - a stopped job continues exactly here")
steps = [("start", "third neighbour\n+ Blossom pairs", i_graph, PURPLE), ("matched", "7B summaries,\n3B entailment", lambda a, x, y, s: i_chip(a, x, y, s, "7B", ORANGE), ORANGE),
         ("summarized", "3B specificity\nfor every summary", i_judge, PURPLE), ("specificity", "parents promoted\nto the next level", i_tree, GREEN),
         ("promoted", "unmatched node\njoins its best pair", i_match, BLUE)]
x0, w, gap = 70, 318, 40
for j, (name, desc, ic, c) in enumerate(steps):
    x = x0 + j * (w + gap)
    rbox(ax, x, 190, w, 470, fc=TINT[c])
    ax.add_patch(FancyBboxPatch((x, 190), w, 16, boxstyle="round,pad=0,rounding_size=8", fc=c, ec="none", zorder=3))
    ax.add_patch(Circle((x + w / 2, 320), 74, fc=BG, ec=INK, lw=LW, zorder=3)); ic(ax, x + w / 2, 320, 104)
    T(ax, x + w / 2, 440, f"“{name}”", 19, bold=True, box=(x, 190, x + w, 660))
    for q, line_ in enumerate(desc.split("\n")):
        T(ax, x + w / 2, 492 + q * 36, line_, 15, color=INK2, box=(x, 190, x + w, 660))
    ax.add_patch(Circle((x + w / 2, 610), 26, fc=BG, ec=INK, lw=1.8, zorder=3)); i_save(ax, x + w / 2, 610, 40, c)
    badge(ax, x + w - 6, 196, j + 1, c)
    if j < 4:
        arrow(ax, [(x + w + 2, 425), (x + w + gap - 4, 425)])
arrow(ax, [(x0 + 4 * (w + gap) + w / 2, 660), (x0 + 4 * (w + gap) + w / 2, 712), (x0 + w / 2, 712), (x0 + w / 2, 664)], color=ORANGE,
      label="next level", lpos=(960, 712), lsize=15)
info = [(i_clock, BLUE, "Every 15 minutes", "saved by a background thread"),
        (i_save, PURPLE, "After every step", "temp file + rename (atomic)"),
        (i_loop, ORANGE, "Before the time limit", "USR1 → save → resubmit")]
for j, (ic, c, a_, b_) in enumerate(info):
    x = 70 + j * 600
    rbox(ax, x, 790, 560, 220, fc=TINT[c])
    ax.add_patch(Circle((x + 92, 900), 62, fc=BG, ec=INK, lw=LW, zorder=3)); ic(ax, x + 92, 900, 86)
    T(ax, x + 178, 868, a_, 18, bold=True, ha="left", box=(x, 790, x + 560, 1010))
    T(ax, x + 178, 922, b_, 14, color=INK2, ha="left", box=(x, 790, x + 560, 1010))
ok &= finish(fig, ax, "level_stages")

# ================================================================= 5) runtime on one GPU node
fig, ax = canvas("One GPU node runs everything", "Two local vLLM servers share one GPU; the job saves before its time limit and resubmits itself")
rbox(ax, 60, 160, 330, 470, fc=TINT[BLUE])
ax.add_patch(Circle((225, 290), 80, fc=BG, ec=INK, lw=LW, zorder=3)); i_terminal(ax, 225, 290, 110)
T(ax, 225, 415, "SLURM", 20, bold=True, box=(60, 160, 390, 630))
for q, s_ in enumerate(["sbatch", "scripts/run_pipeline.sh", "48 h per job"]):
    T(ax, 225, 465 + q * 40, s_, 15, color=INK2, box=(60, 160, 390, 630))
rbox(ax, 470, 160, 1390, 470, fc="#fafafa", lw=3.2)
T(ax, 500, 200, "GPU node", 19, bold=True, ha="left")
ax.add_patch(Circle((610, 330), 82, fc=BG, ec=INK, lw=LW, zorder=3)); i_gpu(ax, 610, 330, 120)
T(ax, 610, 450, "one GPU", 17, bold=True)
T(ax, 610, 488, "two vLLM servers", 14, color=INK2)
srv = [("Qwen2.5-7B", "port 8000 · 50 % memory", "7B", ORANGE, 300), ("Qwen2.5-3B", "port 8001 · 30 % memory", "3B", PURPLE, 495)]
for name, sub, lab, c, y in srv:
    rbox(ax, 760, y - 70, 470, 150, fc=TINT[c])
    ax.add_patch(Circle((836, y + 5), 50, fc=BG, ec=INK, lw=LW, zorder=3)); i_chip(ax, 836, y + 5, 70, lab, c)
    T(ax, 908, y - 14, name, 18, bold=True, ha="left", box=(760, y - 70, 1230, y + 80))
    T(ax, 908, y + 28, sub, 14, color=INK2, ha="left", box=(760, y - 70, 1230, y + 80))
    arrow(ax, [(692, 330), (726, 330), (726, y + 5), (760 - 4, y + 5)], lw=2.6, z=4)
py = [("main_all_base.py", "builds the tree"), ("evaluate.py", "post-hoc evaluation"), ("build_viewer.py", "viewer + figures")]
for q, (a_, b_) in enumerate(py):
    y = 225 + q * 135
    rbox(ax, 1320, y, 500, 110, fc=TINT[GREEN])
    T(ax, 1350, y + 38, a_, 17, bold=True, ha="left", box=(1320, y, 1820, y + 110))
    T(ax, 1350, y + 76, b_, 14, color=INK2, ha="left", box=(1320, y, 1820, y + 110))
    if q < 2:
        arrow(ax, [(1570, y + 110), (1570, y + 135 - 4)], lw=2.6, z=4)
arrow(ax, [(1320, 280), (1234, 300)], lw=2.6, color=ORANGE, z=4)
arrow(ax, [(1320, 415), (1234, 495)], lw=2.6, color=PURPLE, z=4)
arrow(ax, [(1320, 320), (1234, 470)], lw=2.6, color=PURPLE, z=4)
arrow(ax, [(390, 395), (470 - 4, 395)])
# timeline
T(ax, 60, 700, "Long runs: save, stop, resubmit, continue", 20, bold=True, ha="left")
jobs = [("job 1", BLUE, 70), ("job 2", ORANGE, 690), ("job 3", PURPLE, 1310)]
for j, (name, c, x) in enumerate(jobs):
    rbox(ax, x, 760, 520, 110, fc=TINT[c])
    T(ax, x + 30, 795, name, 18, bold=True, ha="left", box=(x, 760, x + 520, 870))
    T(ax, x + 30, 838, ["level 0 → level k", "resume at level k, same step", "… until the root → done"][j], 14, color=INK2, ha="left", box=(x, 760, x + 520, 870))
    if j < 2:
        arrow(ax, [(x + 520, 815), (x + 620 - 4, 815)], color=RED)
        T(ax, x + 570, 915, "USR1 15 min\nbefore the limit", 13, color=RED, bold=True)
T(ax, 960, 1010, "save → exit 99 → sbatch again (at most 8 times) → continue at the saved level and step", 16, color=INK2, italic=True)
ok &= finish(fig, ax, "runtime")

# ================================================================= 6) user journeys
fig, ax = canvas("Two ways to use this repository", "Explore the finished tree in the browser, or rebuild it yourself on a GPU cluster")
lanes = [("Explore", BLUE, i_user, [("Open the viewer", "viewer_5286.html", i_browser),
                                     ("Pick a colour", "review score or LLM metric", i_chart),
                                     ("Zoom and click", "radial or top-down layout", i_tree),
                                     ("Read a node", "summary, scores, children", i_paper)]),
         ("Rebuild", ORANGE, lambda a, x, y, s: i_user(a, x, y, s, ORANGE),
          [("Clone + LFS pull", "git clone · git lfs pull", i_terminal), ("Set up once", "bash scripts/setup_env.sh", lambda a, x, y, s: i_chip(a, x, y, s, "pip", GREEN)),
           ("Submit the job", "sbatch scripts/run_pipeline.sh", i_gpu), ("Check progress", "bash scripts/status.sh", i_clock)])]
for li, (name, c, uic, steps) in enumerate(lanes):
    y = 175 + li * 440
    rbox(ax, 50, y, 1820, 390, fc=TINT[c], lw=3.0)
    ax.add_patch(Circle((175, y + 160), 82, fc=BG, ec=INK, lw=LW, zorder=3)); uic(ax, 175, y + 160, 120)
    T(ax, 175, y + 285, name, 22, bold=True, color=c)
    for j, (a_, b_, ic) in enumerate(steps):
        x = 330 + j * 390
        rbox(ax, x, y + 40, 350, 310, fc=BG)
        ax.add_patch(Circle((x + 175, y + 140), 66, fc=TINT[c], ec=INK, lw=LW, zorder=3)); ic(ax, x + 175, y + 140, 92)
        T(ax, x + 175, y + 248, a_, 18, bold=True, box=(x, y + 40, x + 350, y + 350))
        T(ax, x + 175, y + 296, b_, 13, color=INK2, box=(x, y + 40, x + 350, y + 350))
        badge(ax, x + 344, y + 46, j + 1, c)
        if j < 3:
            arrow(ax, [(x + 350, y + 195), (x + 390 - 4, y + 195)], lw=3)
ok &= finish(fig, ax, "user_journeys")

if not ok:
    sys.exit("diagram check failed (text outside its card or overlapping) - see PROBLEMS above")
