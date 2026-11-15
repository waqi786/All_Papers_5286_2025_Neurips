# Agreement between judges on the sampled items. Writes results/report.md and results/agreement.csv.
import json, os, sys, itertools, collections
import numpy as np
from scipy.stats import pearsonr, spearmanr
HERE = os.path.dirname(os.path.abspath(__file__))
items = {x["item"]: x for x in map(json.loads, open(os.path.join(HERE, "sample/items.jsonl")))}
JUDGES = [j for j in ["qwen3b", "qwen3b_r2", "qwen14b", "qwen32b", "qwen72b", "luna"] if os.path.exists(os.path.join(HERE, "results", j + ".jsonl"))]
S = {}
for j in JUDGES:
    S[j] = {}
    for l in open(os.path.join(HERE, "results", j + ".jsonl")):
        r = json.loads(l); S[j][r["call"]] = r["score"]
# stored scores from the original pipeline run (3B), where they exist
orig = {}
for it in items.values():
    i = it["item"]
    if it["orig_sA"] is not None: orig[f"{i}|intree|A"], orig[f"{i}|intree|B"] = it["orig_sA"], it["orig_sB"]
    for lf in it["leaves"]: orig[f"{i}|faith|{lf['id']}"], orig[f"{i}|info|{lf['id']}"] = lf["orig_faith"], lf["orig_info"]
    if it["outsider"]: orig[f"{i}|sfaith|{it['outsider']['id']}"], orig[f"{i}|sinfo|{it['outsider']['id']}"] = it["outsider"]["orig_faith"], it["outsider"]["orig_info"]
S["orig3b"] = {k: v for k, v in orig.items() if v is not None}
ALL = ["orig3b"] + JUDGES
kind = lambda c: c.split("|")[1]
KINDS = ["intree", "faith", "info", "sfaith", "sinfo"]
NAMES = {"intree": "in-tree entailment (per child)", "faith": "faithfulness", "info": "informativeness", "sfaith": "specificity faithfulness", "sinfo": "specificity informativeness"}

def agree(a, b, k=None):
    ks = [c for c in S[a] if c in S[b] and (k is None or kind(c) == k)]
    if len(ks) < 5: return None
    x = np.array([S[a][c] for c in ks]); y = np.array([S[b][c] for c in ks])
    pr = pearsonr(x, y)[0] if x.std() > 0 and y.std() > 0 else float("nan")
    sr = spearmanr(x, y)[0] if x.std() > 0 and y.std() > 0 else float("nan")
    return dict(n=len(ks), pearson=pr, spearman=sr, mad=float(np.abs(x - y).mean()), mean_a=float(x.mean()), mean_b=float(y.mean()))

def item_metrics(j):  # per-item paper metrics under judge j
    out = {}
    for i, it in items.items():
        s = S[j]; a, b = s.get(f"{i}|intree|A"), s.get(f"{i}|intree|B")
        fa = [s.get(f"{i}|faith|{lf['id']}") for lf in it["leaves"]]; inf = [s.get(f"{i}|info|{lf['id']}") for lf in it["leaves"]]
        o = it["outsider"]; sf = s.get(f"{i}|sfaith|{o['id']}") if o else None; si = s.get(f"{i}|sinfo|{o['id']}") if o else None
        m = {}
        if a is not None and b is not None: m["entail1"], m["entail2"] = (a + b) / 2, min(a, b)
        if None not in fa: m["faith"] = sum(fa) / 2
        if None not in inf: m["info"] = sum(inf) / 2
        if sf is not None: m["sfaith"] = sf
        if si is not None: m["sinfo"] = si
        out[i] = m
    return out

lines = ["# Judge validation report", "", f"Judges found: {', '.join(JUDGES)} (+ orig3b = scores stored by the original pipeline run)", "",
         "Calls per judge: " + ", ".join(f"{j}={len(S[j])}" for j in ALL), ""]
rows = []
refs = [r for r in ["qwen72b", "luna"] if r in JUDGES]
for ref in refs:
    lines += [f"## Agreement with {ref} (call level)", "", "| judge | score | n | Pearson | Spearman | mean abs diff | mean judge | mean " + ref + " |", "|---|---|---|---|---|---|---|---|"]
    for j in ALL:
        if j == ref: continue
        for k in KINDS + [None]:
            r = agree(j, ref, k)
            if not r: continue
            name = NAMES.get(k, "ALL calls")
            lines.append(f"| {j} | {name} | {r['n']} | {r['pearson']:.3f} | {r['spearman']:.3f} | {r['mad']:.3f} | {r['mean_a']:.3f} | {r['mean_b']:.3f} |")
            rows.append(dict(ref=ref, judge=j, score=k or "all", **r))
    lines.append("")
lines += ["## Pairwise Spearman, all calls (overlapping calls only)", "", "| | " + " | ".join(ALL) + " |", "|---" * (len(ALL) + 1) + "|"]
for a in ALL:
    cells = []
    for b in ALL:
        r = agree(a, b) if a != b else None
        cells.append("1" if a == b else (f"{r['spearman']:.2f} (n={r['n']})" if r else "-"))
    lines.append(f"| {a} | " + " | ".join(cells) + " |")
lines += ["", "## Do the paper's conclusions hold under each judge?", "",
          "Means over the sampled items. Specificity holds if own-subtree informativeness > outsider informativeness.", "",
          "| judge | items | entail1 | entail2 | faith | info | outsider faith | outsider info | info - outsider info (levels 1-3) | info L1-3 / L4-7 / L8-12 |", "|---|---|---|---|---|---|---|---|---|---|"]
for j in JUDGES:
    M = item_metrics(j)
    def mean(key, lv=None, ids=None):
        v = [m[key] for i, m in M.items() if key in m and (lv is None or lv[0] <= items[i]["level"] <= lv[1])]
        return (np.mean(v), len(v)) if v else (float("nan"), 0)
    low = [M[i]["info"] - M[i]["sinfo"] for i in M if "info" in M[i] and "sinfo" in M[i] and items[i]["level"] <= 3]
    n = sum(1 for m in M.values() if "entail2" in m)
    lines.append(f"| {j} | {n} | {mean('entail1')[0]:.3f} | {mean('entail2')[0]:.3f} | {mean('faith')[0]:.3f} | {mean('info')[0]:.3f} | {mean('sfaith')[0]:.3f} | {mean('sinfo')[0]:.3f} | "
                 f"{(np.mean(low) if low else float('nan')):+.3f} | {mean('info',(1,3))[0]:.2f} / {mean('info',(4,7))[0]:.2f} / {mean('info',(8,12))[0]:.2f} |")
lines += ["", "## Per-level mean entail2", "", "| level | " + " | ".join(JUDGES) + " |", "|---" * (len(JUDGES) + 1) + "|"]
IM = {j: item_metrics(j) for j in JUDGES}
for L in range(1, 13):
    cells = []
    for j in JUDGES:
        v = [m["entail2"] for i, m in IM[j].items() if "entail2" in m and items[i]["level"] == L]
        cells.append(f"{np.mean(v):.2f} (n={len(v)})" if v else "-")
    lines.append(f"| {L} | " + " | ".join(cells) + " |")
open(os.path.join(HERE, "results", "report.md"), "w").write("\n".join(lines) + "\n")
import csv
with open(os.path.join(HERE, "results", "agreement.csv"), "w", newline="") as fh:
    if rows:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("\n".join(lines))
