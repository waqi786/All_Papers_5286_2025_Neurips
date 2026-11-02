"""
Build the interactive 5286-paper tree viewer.

  python visualisation/build_viewer.py                      # uses the defaults below
  python visualisation/build_viewer.py --eval none          # tree metrics only (preview)

Inputs (read-only):
  --tree      results/UF_random_prompts_all_base_blossom.json              (the tree)
  --eval      results/eval_outputs/UF_random_prompts_all_base_blossom_eval.json
              (post-hoc 3B evaluation; used for faithfulness / informativeness /
               specificity when it exists, otherwise the in-tree values are used)
  --csv       data/neurips_all.csv   (official NeurIPS review scores)
  --template  visualisation/viewer_template.html
Output:
  --out       visualisation/viewer_5286.html  (one self-contained file, open in a browser)

Review scores (same rule as the 512 tree): a paper gets the mean (avg_*) and sample
variance (var_*) over its reviewers; every parent gets the mean of its children.
Colours (same as the 512 viewer): avg_* 1 -> 6 red -> green, var_* 0 -> 0.5 green -> red,
0-1 metrics red -> green. Nothing is invented: a paper not found in the CSV stays grey.
"""
import argparse, collections, csv, json, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--tree", default=os.path.join(ROOT, "results/UF_random_prompts_all_base_blossom.json"))
ap.add_argument("--eval", default=os.path.join(ROOT, "results/eval_outputs/UF_random_prompts_all_base_blossom_eval.json"))
ap.add_argument("--csv", default=os.path.join(ROOT, "data/neurips_all.csv"))
ap.add_argument("--template", default=os.path.join(HERE, "viewer_template.html"))
ap.add_argument("--out", default=os.path.join(HERE, "viewer_5286.html"))
ap.add_argument("--make-template-from", default=None,
                help="one-time: build viewer_template.html from an existing viewer html")
a = ap.parse_args()

PLACEHOLDER = "window.__EMBEDDED_TREE_DATA__ = /*__TREE_DATA__*/null;window.__PRECOMPUTED__ = false;"
COLOR_JS = r"""
const _hex=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));
const _toLab=c=>{let [r,g,b]=c.map(v=>{v/=255;return v<=0.04045?v/12.92:Math.pow((v+0.055)/1.055,2.4);});let x=(r*0.4124+g*0.3576+b*0.1805)/0.95047,y=r*0.2126+g*0.7152+b*0.0722,z=(r*0.0193+g*0.1192+b*0.9505)/1.08883;const f=t=>t>0.008856?Math.cbrt(t):7.787*t+16/116;x=f(x);y=f(y);z=f(z);return [116*y-16,500*(x-y),200*(y-z)];};
const _fromLab=([L,a,b])=>{let y=(L+16)/116,x=a/500+y,z=y-b/200;const g=t=>t*t*t>0.008856?t*t*t:(t-16/116)/7.787;x=g(x)*0.95047;y=g(y);z=g(z)*1.08883;let r=x*3.2406+y*-1.5372+z*-0.4986,gg=x*-0.9689+y*1.8758+z*0.0415,bb=x*0.0557+y*-0.2040+z*1.0570;return '#'+[r,gg,bb].map(v=>{v=v>0.0031308?1.055*Math.pow(v,1/2.4)-0.055:12.92*v;return Math.round(Math.max(0,Math.min(1,v))*255).toString(16).padStart(2,'0');}).join('');};
const _ramp=(dom,cols)=>{const labs=cols.map(c=>_toLab(_hex(c)));return v=>{v=Math.max(dom[0],Math.min(dom[dom.length-1],v));let j=1;while(j<dom.length-1&&v>dom[j])j++;const t=(v-dom[j-1])/((dom[j]-dom[j-1])||1);const A=labs[j-1],B=labs[j];return _fromLab([0,1,2].map(q=>A[q]+(B[q]-A[q])*t));};};
const _avgRamp=_ramp([1,2.5,4,5,6],['#b00020','#ff7f0e','#ffdd57','#98df8a','#2ca02c']);
const _varRamp=_ramp([0,0.15,0.3,0.5],['#2ca02c','#98df8a','#ffbb78','#d62728']);
const _unitRamp=_ramp([0,0.25,0.5,0.75,1],['#b00020','#ff7f0e','#ffdd57','#98df8a','#2ca02c']);
const scoreColor=(v,k)=>k.startsWith('var_')?_varRamp(v):k.startsWith('avg_')?_avgRamp(v):_unitRamp(v);
"""

# ------------------------------------------------- one-time: template from old viewer
if a.make_template_from:
    html = open(a.make_template_from, encoding="utf-8").read()
    m = re.search(r"window\.__EMBEDDED_TREE_DATA__\s*=\s*", html)
    _, end = json.JSONDecoder().raw_decode(html, m.end())
    m2 = re.match(r"\s*;\s*window\.__PRECOMPUTED__\s*=\s*(true|false)\s*;", html[end:])
    tail_start = end + (m2.end() if m2 else 0)
    head, tail = html[:m.start()], html[tail_start:]
    for old, new in [
        ("const SPECTRAL=", COLOR_JS + "const SPECTRAL="),
        ("const colorOf=i=>bin[i]<0?css('--missing'):binColors[bin[i]];",
         "const colorOf=i=>{const v=getVal(data[i],state.metric);return v===null?css('--missing'):scoreColor(v,state.metric);};"),
        ("binInfo.missing=missing;state.off.clear();renderLegend();}",
         "binInfo.missing=missing;binColors=binInfo.map(b=>b.n?scoreColor((b.min+b.max)/2,k):css('--missing'));state.off.clear();renderLegend();}"),
        ("quantile bins · click to isolate", "score bins · red = low, green = high · click to isolate"),
    ]:
        if (head + tail).count(old) != 1:
            sys.exit(f"ERROR: template anchor not found once: {old[:50]!r}")
        head, tail = head.replace(old, new), tail.replace(old, new)
    open(a.template, "w", encoding="utf-8").write(head + PLACEHOLDER + tail)
    print(f"template written: {a.template} ({os.path.getsize(a.template) // 1024} KB)")
    sys.exit(0)

# ------------------------------------------------------------------ load the tree
def load_levels(p):
    d = json.load(open(p, encoding="utf-8"))
    return d["levels"]

levels = load_levels(a.tree)
nodes = [n for l in levels for n in l["nodes"]]
by_id = {n["id"]: n for n in nodes}
print(f"tree: {len(levels)} levels, {len(nodes)} nodes")

post = {}
if a.eval and a.eval.lower() != "none" and os.path.exists(a.eval):
    for n in (n for l in load_levels(a.eval) for n in l["nodes"]):
        if n.get("_eval_done"):
            post[n["id"]] = n
    inner = sum(len(l["nodes"]) for l in levels[1:])
    print(f"post-hoc evaluation: {len(post)}/{inner} internal nodes evaluated"
          + ("" if len(post) == inner else "  (PARTIAL - the rest use in-tree values)"))
else:
    print("post-hoc evaluation: not used (in-tree metrics only)")

# ------------------------------------------------------- real NeurIPS review scores
def norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()

FIELDS = ["rating", "quality", "clarity", "significance", "originality"]
csv.field_size_limit(10 ** 9)
by_title = collections.defaultdict(list)
by_abs = {}
for r in csv.DictReader(open(a.csv, encoding="utf-8", errors="replace")):
    sc = {}
    for f in FIELDS:
        vals = []
        for j in range(1, 6):
            try:
                vals.append(float((r.get(f"{f}_{j}") or "").strip()))
            except ValueError:
                pass
        if vals:
            sc[f"avg_{f}"] = round(statistics.mean(vals), 4)
            sc[f"var_{f}"] = round(statistics.variance(vals), 4) if len(vals) > 1 else 0.0
    t, ab = norm(r.get("title")), norm(r.get("abstract"))
    if t:
        by_title[t].append((ab, sc))
    if len(ab) >= 80:
        by_abs[ab[:80]] = sc
lengths = sorted({len(t) for t in by_title}, reverse=True)

children = collections.defaultdict(list)
for n in nodes:
    for p in n.get("parent") or []:
        if p in by_id:
            children[p].append(n["id"]); break
REV = [f"{p}_{f}" for f in FIELDS for p in ("avg", "var")]
review = {}
leaves = [n for n in levels[0]["nodes"]]
matched = 0
for n in leaves:
    text = norm(n.get("prompt"))
    sc = None
    for L in lengths:
        c = by_title.get(text[:L])
        if c and (len(text) == L or not text[L].isalnum()):  # whole title only ("paper 3" must not match "paper 35")
            sc = c[0][1]
            for ab, s in c:
                if ab[:80] and ab[:80] in text:
                    sc = s; break
            break
    if sc is None:
        sc = next((s for k, s in by_abs.items() if k in text), None)
    if sc:
        review[n["id"]] = sc; matched += 1
print(f"review scores: {matched}/{len(leaves)} papers matched to data/neurips_all.csv")
for l in levels[1:]:
    for n in l["nodes"]:
        sc = {}
        for k in REV:
            v = [review[c][k] for c in children[n["id"]] if c in review and isinstance(review[c].get(k), (int, float))]
            if v:
                sc[k] = round(statistics.mean(v), 4)
        review[n["id"]] = sc

# ------------------------------------------------------------------ viewer data
def num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

out = []
for n in nodes:
    p = post.get(n["id"], {})
    pick = lambda k: num(p.get(k)) if num(p.get(k)) is not None else num(n.get(k))
    d = {"id": str(n["id"]), "parentIds": [str(x) for x in (n.get("parent") or [])][:1],
         "full_text": n.get("prompt") or "", "name": n.get("prompt") or "",
         "entail1": num(n.get("entail_1")), "entail2": num(n.get("entail_2")),
         "similarity": num(n.get("score")), "evalScore": num(n.get("evalScore")),
         "faithfulness1": pick("faithfulness1"), "informativeness1": pick("informativeness1"),
         "specificity_faithfulness": pick("specificity_faithfulness"),
         "specificity_informativeness": pick("specificity_informativeness")}
    for k in REV:
        d[k] = review.get(n["id"], {}).get(k)
    out.append(d)

tpl = open(a.template, encoding="utf-8").read()
if tpl.count(PLACEHOLDER) != 1:
    sys.exit("ERROR: template placeholder missing - rebuild the template with --make-template-from")
html = tpl.replace(PLACEHOLDER, PLACEHOLDER.replace("/*__TREE_DATA__*/null",
                   json.dumps(out, ensure_ascii=False, separators=(",", ":"))))
tmp = a.out + ".tmp"
open(tmp, "w", encoding="utf-8").write(html)
os.replace(tmp, a.out)
avg = sorted(d["avg_rating"] for d in out if d["avg_rating"] is not None)
print(f"avg_rating: min {avg[0]:.2f}  median {avg[len(avg)//2]:.2f}  max {avg[-1]:.2f}  ({len(set(avg))} distinct values)")
print(f"written: {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB) - open it in Chrome")
