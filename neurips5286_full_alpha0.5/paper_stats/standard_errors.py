"""Standard errors for the paper tables that need the HPC files (tree node scores and the 3B judge evaluations).

  Table 1 / appendix Table 4 : words, entail_2, informativeness and balance gap per level (COMPREHEND vs level-aware
                               prompt): mean and SE over the nodes of the level (SE = std / sqrt(n)).
  appendix Table 5           : faithfulness / informativeness of group descriptions at K = 20, 41 and 165, with SE over
                               the groups, for the three tree rows, the new leaf-aware (alpha=0.5) row and the baselines.
Output: paper_stats/standard_errors.{json,md}
"""
import json, math, os, statistics as st
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); FD = os.path.dirname(HERE); REPO = os.path.dirname(FD)
R = lambda *a: os.path.join(REPO, "results", *a)

def load(p):
    try:
        with open(p) as f: return json.load(f)
    except Exception as e:
        print("  missing/unreadable:", p, type(e).__name__); return None
def eval_of(tree_path):
    return os.path.join(os.path.dirname(tree_path), "eval_outputs", os.path.basename(tree_path)[:-5] + "_eval.json")
def ms(xs):
    xs = [float(x) for x in xs if isinstance(x, (int, float)) and not (isinstance(x, float) and math.isnan(x))]
    if not xs: return None
    return {"mean": st.mean(xs), "se": (st.stdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 else None, "n": len(xs)}

_emb = []
def embed(texts):
    if not _emb:
        from sentence_transformers import SentenceTransformer
        _emb.append(SentenceTransformer("all-mpnet-base-v2"))
    X = _emb[0].encode(texts, batch_size=64, convert_to_numpy=True, show_progress_bar=False)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

OUT = {"table1_levels": {}, "table5": {}}
TREES = {"COMPREHEND prompt": R("UF_random_prompts_all_base_blossom.json"),
         "Level-aware prompt": R("experiments", "level_aware", "UF_random_prompts_all_base_blossom.json"),
         "Centroid + level-aware": R("experiments", "centroid_la", "UF_random_prompts_all_base_blossom.json")}

# ---------------- Table 1 / Table 4
for name in ("COMPREHEND prompt", "Level-aware prompt"):
    t = load(TREES[name]); e = load(eval_of(TREES[name]))
    if not t: continue
    by = {n["id"]: n for l in t["levels"] for n in l["nodes"]}; rows = {}
    for k in range(1, len(t["levels"])):
        ns = t["levels"][k]["nodes"]; ev = e["levels"][k]["nodes"] if e else []
        row = {"nodes": len(ns), "words": ms(len(str(n["prompt"]).split()) for n in ns),
               "entail_2": ms(n.get("entail_2") for n in ns), "informativeness": ms(n.get("informativeness1") for n in ev)}
        trip = [(n["prompt"], by[n["children"][0]]["prompt"], by[n["children"][1]]["prompt"]) for n in ns if len(n.get("children") or []) >= 2]
        if trip and k >= len(t["levels"]) - 6:
            E = embed([x for tr in trip for x in tr]).reshape(len(trip), 3, -1)
            row["balance_gap"] = ms(abs(float(v[0] @ v[1] - v[0] @ v[2])) for v in E)
        rows[k] = row
    OUT["table1_levels"][name] = rows
    print("table 1:", name, "done", flush=True)

# ---------------- Table 5
def k_level(t, K): return min(range(1, len(t["levels"])), key=lambda k: abs(len(t["levels"][k]["nodes"]) - K))
for K in (20, 41, 165):
    rows = {}
    for name, p in TREES.items():
        t = load(p); e = load(eval_of(p))
        if t and e:
            lv = k_level(t, K); ev = e["levels"][lv]["nodes"]
            rows[name] = {"K": len(ev), "level": lv, "faithfulness": ms(n.get("faithfulness1") for n in ev), "informativeness": ms(n.get("informativeness1") for n in ev)}
    a = [f for f in os.listdir(os.path.join(HERE, "alpha05_judge", "eval_outputs")) if f.endswith("_eval.json")] if os.path.isdir(os.path.join(HERE, "alpha05_judge", "eval_outputs")) else []
    for f in a:
        e = load(os.path.join(HERE, "alpha05_judge", "eval_outputs", f)); ev = e["levels"][1]["nodes"]
        if abs(len(ev) - K) <= 2:
            rows["Leaf-aware (alpha=0.5)"] = {"K": len(ev), "faithfulness": ms(n.get("faithfulness1") for n in ev), "informativeness": ms(n.get("informativeness1") for n in ev)}
    for folder in (R("experiments", "baselines"), R("experiments", "baselines_k165")):
        d = os.path.join(folder, "eval_outputs")
        if not os.path.isdir(d): continue
        for f in sorted(os.listdir(d)):
            if not f.endswith("_eval.json"): continue
            e = load(os.path.join(d, f)); ev = e["levels"][1]["nodes"]
            if abs(len(ev) - K) <= 2:
                lab = {"llm": "LLM sum.", "keywords": "keywords"}
                m, rest = f.split("_K", 1); rep = rest.split("_")[1]
                rows[f"{m} + {lab.get(rep, rep)}"] = {"K": len(ev), "faithfulness": ms(n.get("faithfulness1") for n in ev), "informativeness": ms(n.get("informativeness1") for n in ev)}
    OUT["table5"][str(K)] = rows
json.dump(OUT, open(os.path.join(HERE, "standard_errors.json"), "w"), indent=1)

f = lambda x: "-" if not x else (f"{x['mean']:.2f} ± {x['se']:.2f}" if x.get("se") is not None else f"{x['mean']:.2f}")
L = ["# Standard errors for the paper tables (mean ± SE, SE = std / sqrt(n) over nodes or groups)", ""]
for name, rows in OUT["table1_levels"].items():
    L += [f"## Table 1/4: {name}", "", "| Level | nodes | Words | entail_2 | Inform. | Balance gap |", "|---|---|---|---|---|---|"]
    for k, r in rows.items():
        L.append(f"| {k} | {r['nodes']} | {f(r['words'])} | {f(r['entail_2'])} | {f(r['informativeness'])} | {f(r.get('balance_gap'))} |")
    L.append("")
for K, rows in OUT["table5"].items():
    L += [f"## Table 5: K = {K}", "", "| Description | K | Faith. | Inform. |", "|---|---|---|---|"]
    for name, r in rows.items(): L.append(f"| {name} | {r['K']} | {f(r['faithfulness'])} | {f(r['informativeness'])} |")
    L.append("")
open(os.path.join(HERE, "standard_errors.md"), "w").write("\n".join(L))
print("\n".join(L))
