"""Draws the two report diagrams as SVG and renders them to PNG (needs rsvg-convert).
Run inside leafaware_256/:  python make_diagrams.py   ->  analysis/fig_diagram_similarity.png, analysis/fig_diagram_design.png
"""
import os, subprocess
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis")
BLUE, RED, GREY, DARK, GREEN = "#1f5fa8", "#c0392b", "#8c8c8c", "#262626", "#2e7d32"
F = "font-family='Inter, DejaVu Sans, sans-serif'"

def defs():
    return f"""<defs>
<marker id='ah' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='{DARK}'/></marker>
<marker id='ahg' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='6' markerHeight='6' orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='{GREY}'/></marker>
<marker id='ahb' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='{BLUE}'/></marker>
<marker id='ahr' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='{RED}'/></marker>
</defs>"""
def T(x, y, s, size=15, w="normal", c=DARK, a="middle", italic=False):
    st = " font-style='italic'" if italic else ""
    return f"<text xml:space='preserve' x='{x}' y='{y}' {F} font-size='{size}' font-weight='{w}' fill='{c}' text-anchor='{a}'{st}>{s}</text>"
def R(x, y, w, h, fill="#fff", stroke=DARK, rx=10, sw=1.6, dash=None):
    d = f" stroke-dasharray='{dash}'" if dash else ""
    return f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='{rx}' fill='{fill}' stroke='{stroke}' stroke-width='{sw}'{d}/>"
def L(x1, y1, x2, y2, c=DARK, m="ah", sw=1.8, start=False, dash=None):
    d = f" stroke-dasharray='{dash}'" if dash else ""
    ms = f" marker-start='url(#{m})'" if start else ""
    return f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{c}' stroke-width='{sw}' marker-end='url(#{m})'{ms}{d}/>"
def P(d, c=DARK, m="ah", sw=1.8):
    return f"<path d='{d}' fill='none' stroke='{c}' stroke-width='{sw}' marker-end='url(#{m})'/>"
def paper(x, y, s=1.0, c=DARK, fill="#ffffff"):  # document icon, top-left at x,y, size 30x38
    w, h, f = 30 * s, 38 * s, 9 * s
    g = f"<path d='M{x},{y} h{w-f} l{f},{f} v{h-f} h{-w} z' fill='{fill}' stroke='{c}' stroke-width='1.4'/>"
    g += f"<path d='M{x+w-f},{y} v{f} h{f}' fill='none' stroke='{c}' stroke-width='1.2'/>"
    for i in range(3): g += f"<line x1='{x+5*s}' y1='{y+(15+7*i)*s}' x2='{x+w-6*s}' y2='{y+(15+7*i)*s}' stroke='{c}' stroke-width='1.1'/>"
    return g
def vec(x, y, colors):  # embedding vector icon: row of small cells
    return "".join(f"<rect x='{x+i*13}' y='{y}' width='11' height='16' rx='2' fill='{c}' stroke='none'/>" for i, c in enumerate(colors))
def centroid(x, y, c=RED):
    return (f"<circle cx='{x}' cy='{y}' r='17' fill='#fff' stroke='{c}' stroke-width='2'/>"
            f"<circle cx='{x}' cy='{y}' r='4.5' fill='{c}'/>"
            f"<line x1='{x-11}' y1='{y}' x2='{x-7}' y2='{y}' stroke='{c}' stroke-width='1.6'/><line x1='{x+7}' y1='{y}' x2='{x+11}' y2='{y}' stroke='{c}' stroke-width='1.6'/>"
            f"<line x1='{x}' y1='{y-11}' x2='{x}' y2='{y-7}' stroke='{c}' stroke-width='1.6'/><line x1='{x}' y1='{y+7}' x2='{x}' y2='{y+11}' stroke='{c}' stroke-width='1.6'/>")
def node(x, y, name, w=180, h=86):
    g = R(x, y, w, h, fill="#e8f0fa", stroke=BLUE, rx=12, sw=2)
    g += T(x + w / 2, y + 26, f"Node {name}", 16, "bold")
    g += T(x + w / 2, y + 46, "summary text", 13, c="#444")
    g += vec(x + w / 2 - 32, y + 56, ["#9ec5ea", "#4f8fd0", "#c9def3", "#2e6db4", "#8ab8e4"])
    return g
def save(svg, name, W, H):
    p = os.path.join(OUT, name)
    open(p.replace(".png", ".svg"), "w").write(svg)
    subprocess.run(["rsvg-convert", "-z", "2.5", "-b", "white", "-o", p, p.replace(".png", ".svg")], check=True)

# =============================================================== Diagram: similarity
W, H = 1600, 640
s = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>", defs()]
# panel (a)
s.append(R(15, 15, 560, 610, fill="#fafafa", stroke="#d0d0d0", rx=14, sw=1.2))
s.append(T(295, 50, "(a) Old method (a = 1)", 19, "bold"))
s.append(T(295, 74, "compare only the two summaries", 14, c="#555", italic=True))
s.append(node(55, 110, "A")); s.append(node(355, 110, "B"))
s.append(L(240, 153, 350, 153, c=BLUE, m="ahb", start=True, sw=2.2))
s.append(T(295, 222, "similarity =", 15, c=BLUE)); s.append(T(295, 244, "cos(text A, text B)", 16, "bold", BLUE))
for cx in (145, 445):
    for i in range(4):
        px = cx - 80 + i * 42; s.append(L(cx, 200, px + 15, 300, c="#c8c8c8", m="ahg", sw=1.2, dash="4 4"))
        s.append(paper(px, 304, 1.0, c="#b5b5b5", fill="#f4f4f4"))
s.append(T(145, 375, "papers under A: not used", 13, c="#888", italic=True)); s.append(T(445, 375, "papers under B: not used", 13, c="#888", italic=True))
s.append(R(135, 440, 320, 80, fill="#ffffff", stroke=BLUE, rx=12, sw=2))
s.append(T(295, 472, "merge score", 15, "bold")); s.append(T(295, 498, "= cos(text A, text B)", 15, c=BLUE))
s.append(L(295, 254, 295, 434, c=BLUE, m="ahb", sw=1.8, dash="0"))
# panel (b)
s.append(R(595, 15, 990, 610, fill="#fafafa", stroke="#d0d0d0", rx=14, sw=1.2))
s.append(T(1090, 50, "(b) New method (a = 0.5, used from level 2 upward)", 19, "bold"))
s.append(T(1090, 74, "compare the summaries AND the papers under each node", 14, c="#555", italic=True))
AX, BX = 640, 1360   # node x
s.append(node(AX, 110, "A")); s.append(node(BX, 110, "B"))
s.append(L(AX + 185, 153, BX - 5, 153, c=BLUE, m="ahb", start=True, sw=2.2))
s.append(f"<circle cx='1090' cy='131' r='13' fill='{BLUE}'/>" + T(1090, 136, "1", 14, "bold", "#fff"))
s.append(T(1090, 180, "cos(text A, text B)", 16, "bold", BLUE))
for cx, nm in ((AX + 90, "A"), (BX + 90, "B")):
    for i in range(4):
        px = cx - 80 + i * 42
        s.append(L(cx, 200, px + 15, 262, c=GREY, m="ahg", sw=1.3))
        s.append(paper(px, 266, 1.0))
        s.append(L(px + 15, 308, cx, 392, c=RED, m="ahr", sw=1.3))
    if nm == "A": s.append(T(cx + 102, 292, "papers", 13, c="#555", a="start"))
    else: s.append(T(cx - 92, 292, "papers", 13, c="#555", a="end"))
    s.append(centroid(cx, 412))
    s.append(T(cx, 452, f"average paper embedding of {nm}", 13, c=RED))
    s.append(T(cx, 469, "(like a k-means centroid)", 12, c="#888", italic=True))
s.append(L(AX + 112, 412, BX + 68, 412, c=RED, m="ahr", start=True, sw=2.2))
s.append(f"<circle cx='1090' cy='390' r='13' fill='{RED}'/>" + T(1090, 395, "2", 14, "bold", "#fff"))
s.append(T(1090, 438, "cos(avg A, avg B)", 16, "bold", RED))
# combine box
s.append(R(930, 225, 320, 92, fill="#ffffff", stroke=DARK, rx=12, sw=2))
s.append(T(1090, 255, "merge score", 15, "bold"))
s.append(T(1090, 281, "= 0.5 × (1) + 0.5 × (2)", 15))
s.append(T(1090, 303, "pairs with the highest score are merged", 12, c="#666", italic=True))
s.append(L(1090, 190, 1090, 221, c=BLUE, m="ahb", sw=1.8))
s.append(L(1090, 376, 1090, 321, c=RED, m="ahr", sw=1.8))
# general form
s.append(R(640, 505, 900, 100, fill="#ffffff", stroke="#cfcfcf", rx=10, sw=1.2))
s.append(T(1090, 535, "General form:  merge score = a × (1) + (1 - a) × (2)", 15, "bold"))
s.append(T(1090, 562, "a = 1: old method;   a = 0.5: new method;   a = 0: papers only", 14, c="#444"))
s.append(T(1090, 586, "adaptive a = max(0, 1 - level / 8): close to text-only at the bottom, more weight on papers higher up", 13, c="#666"))
s.append("</svg>")
save("\n".join(s), "fig_diagram_similarity.png", W, H)

# =============================================================== Diagram: experiment design
W, H = 1600, 700
s = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>", defs()]
for x, t in [(130, "1  Sample"), (480, "2  Shared lower levels"), (910, "3  Trees with different a"), (1345, "4  Compare and evaluate")]:
    s.append(T(x, 42, t, 17, "bold", "#333"))
s.append("<line x1='20' y1='60' x2='1580' y2='60' stroke='#dddddd' stroke-width='1.5'/>")
cx, cy = 120, 365
s.append(f"<path d='M{cx-65},{cy-60} v120 a65,17 0 0 0 130,0 v-120' fill='#e8f0fa' stroke='{BLUE}' stroke-width='2'/>")
s.append(f"<ellipse cx='{cx}' cy='{cy-60}' rx='65' ry='17' fill='#d6e4f5' stroke='{BLUE}' stroke-width='2'/>")
s.append(T(cx, cy + 4, "5,286", 22, "bold")); s.append(T(cx, cy + 28, "NeurIPS 2025", 13)); s.append(T(cx, cy + 46, "papers", 13))
def tree_icon(x, y, c=DARK):
    pts = [(x, y), (x - 22, y + 22), (x + 22, y + 22), (x - 33, y + 44), (x - 11, y + 44), (x + 11, y + 44), (x + 33, y + 44)]
    g = "".join(f"<line x1='{pts[p][0]}' y1='{pts[p][1]}' x2='{pts[q][0]}' y2='{pts[q][1]}' stroke='{c}' stroke-width='1.6'/>" for p, q in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)])
    return g + "".join(f"<circle cx='{px}' cy='{py}' r='5' fill='#fff' stroke='{c}' stroke-width='1.6'/>" for px, py in pts)
ys = [175, 365, 555]
runs = [["a = 1, 0.75, 0.5,", "0.25, 0, adaptive"], ["a = 1, 0.5,", "adaptive"], ["a = 1, 0.5,", "adaptive"]]
for i, (y, r) in enumerate(zip(ys, runs)):
    s.append(P(f"M187,{cy} H225 V{y} H257"))
    s.append(R(265, y - 55, 170, 110, rx=12))
    for k in range(3): s.append(paper(283 + k * 9, y - 38 + k * 5, 0.95))
    s.append(T(388, y - 12, f"Subset {i+1}", 15, "bold")); s.append(T(388, y + 8, "256 papers", 13)); s.append(T(388, y + 27, f"seed {i+1}", 12, c="#777", italic=True))
    s.append(L(437, y, 478, y))
    s.append(R(485, y - 55, 215, 110, rx=12))
    for k in range(4): s.append(f"<circle cx='{510+k*20}' cy='{y+18}' r='5' fill='#fff' stroke='{DARK}' stroke-width='1.4'/>")
    for k in range(2):
        s.append(f"<circle cx='{520+k*40}' cy='{y-8}' r='5' fill='#fff' stroke='{DARK}' stroke-width='1.4'/>")
        s.append(f"<line x1='{520+k*40}' y1='{y-3}' x2='{510+k*40}' y2='{y+13}' stroke='{DARK}' stroke-width='1.3'/><line x1='{520+k*40}' y1='{y-3}' x2='{530+k*40}' y2='{y+13}' stroke='{DARK}' stroke-width='1.3'/>")
    s.append(T(640, y - 14, "levels 0-1", 14, "bold")); s.append(T(640, y + 6, "built once", 13)); s.append(T(640, y + 25, "same for every a", 12, c="#777", italic=True))
    s.append(L(702, y, 743, y))
    s.append(R(750, y - 55, 320, 110, fill="#fbeeee", stroke=RED, rx=12, sw=2))
    s.append(tree_icon(805, y - 26, c=RED))
    s.append(T(965, y - 22, "Trees", 15, "bold")); s.append(T(965, y, r[0], 13, c=RED)); s.append(T(965, y + 18, r[1], 13, c=RED))
    s.append(T(965, y + 38, "levels 2-7 differ", 12, c="#777", italic=True))
    s.append(P(f"M1072,{y} H1100 V{365 + (i-1)*45} H1132"))
s.append(R(1140, 95, 410, 150, fill="#f2f2f2", stroke=DARK, rx=12))
import random
rnd = random.Random(3); cols = ["#4f8fd0", "#e08e3c", "#57a05a"]
for k, (bx, by) in enumerate([(1180, 145), (1215, 180), (1172, 205)]):
    for _ in range(6): s.append(f"<circle cx='{bx + rnd.uniform(-12,12):.1f}' cy='{by + rnd.uniform(-9,9):.1f}' r='4' fill='{cols[k]}'/>")
s.append(T(1385, 135, "Baselines (same number of groups)", 15, "bold"))
s.append(T(1385, 162, "k-means", 14)); s.append(T(1385, 184, "Ward", 14)); s.append(T(1385, 206, "balanced k-means (same group sizes)", 14))
s.append(L(1345, 247, 1345, 280))
s.append(R(1140, 285, 410, 230, fill="#ecf5ec", stroke=GREEN, rx=12, sw=2))
s.append(f"<line x1='1165' y1='335' x2='1165' y2='400' stroke='{DARK}' stroke-width='1.5'/><line x1='1165' y1='400' x2='1232' y2='400' stroke='{DARK}' stroke-width='1.5'/>")
for k, hgt in enumerate([45, 30, 52, 22]): s.append(f"<rect x='{1172+k*15}' y='{400-hgt}' width='10' height='{hgt}' fill='{GREEN}'/>")
s.append(T(1395, 318, "Evaluation", 16, "bold"))
for k, t in enumerate(["review-score η² (5 scores)", "vs. random groups of the same sizes", "summary quality (entail, faithfulness)", "match with primary areas (NMI, purity)", "direct match with k-means (ARI, NMI)"]):
    s.append(T(1252, 350 + k * 27, "• " + t, 13.5, a="start"))
s.append(T(800, 670, "12 tree runs in total (one Slurm GPU job each on Anvil). The analysis needs no GPU.", 14, c="#555", italic=True))
s.append("</svg>")
save("\n".join(s), "fig_diagram_design.png", W, H)
print("DIAGRAMS_DONE")
