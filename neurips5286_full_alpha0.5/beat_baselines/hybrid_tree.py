"""Experiment A: Hybrid ROOTS trees for the upper levels, then the intrusion test and the navigation test.

The lower levels are kept from the leaf-aware tree (a=0.5) up to a start level s; above s the groups are rebuilt.
Variants (name = construction + start level):

  hyb_ward_L4, hyb_ward_L2, hyb_ward_L1 : Ward-Blossom (at level 1 Ward cost = cosine pairing, so L1 is the same as L0). At every level an exact minimum-cost perfect matching (Blossom) on the Ward merge cost
                n_a n_b / (n_a + n_b) * ||mu_a - mu_b||^2 of the groups' paper centroids (size-aware, uses the papers,
                not the node sentences). An odd group left over joins the pair it fits best (same counts as the tree:
                330, 165, 82, 41, 20, 10, 5, 2, 1).
  hyb_topdown_L2 : top-down balanced bisection. The 1,321 level-2 groups are split recursively into two halves of equal paper
                count (2-means on the group centroids), which sees the whole collection at every split.
                Level with K groups = the first K nodes reached when the largest node is always split first.

Topic sentences of every new node are written bottom-up by Qwen2.5-7B with the same common-sentence prompt and the
level-aware guidance (prompts/p1_common_abstract.txt), so every paper still implies all of its ancestors.

Tests (same code and items as ../full_intrusion_desc.py): intrusion on 7 methods (both old trees, k-means,
balanced k-means, Ward and all hybrid variants), levels L3-L10; navigation on every hybrid variant (own sentences and LLM
descriptions). Results: results/hybrid_*.{json,md}. Resumable: generated texts are cached in results/hybrid_cache.json.
"""
import json, math, os, re, time
import numpy as np
import networkx as nx
import common as C

T0 = time.time()
D = C.load(); X, texts, K = D["X"], D["texts"], D["K"]; new = D["trees"]["new_a0.5"]
Xu = C.unit(X); N = len(texts)
VARIANTS = [("hyb_ward_L4", "ward", 4), ("hyb_ward_L2", "ward", 2), ("hyb_topdown_L2", "topdown", 2), ("hyb_ward_L1", "ward", 1)]
KNN = 30                                       # sparse candidate graph (like ROOTS) when a level has more than 700 groups
def start_units(s):
    lab = new.labels(s); S = new.descriptions(s)
    return [np.where(lab == c)[0] for c in range(lab.max() + 1)], S
print(f"{N} papers", flush=True)

def cen(idx): return Xu[idx].mean(0)

# ------------------------------------------------------------------ hyb_ward: Ward-Blossom from level 4 up
def ward_blossom(units, s):
    nodes = [dict(papers=u, kids=None, unit=i) for i, u in enumerate(units)]
    level = s; levels = {s: list(range(len(nodes)))}
    while len(levels[level]) > 1:
        cur = levels[level]; n = len(cur)
        mu = np.array([cen(nodes[i]["papers"]) for i in cur]); sz = np.array([len(nodes[i]["papers"]) for i in cur], float)
        if n <= 700:
            A, B = np.triu_indices(n, 1)
        else:
            S = mu @ mu.T; np.fill_diagonal(S, -9); nn = np.argpartition(-S, KNN, axis=1)[:, :KNN]
            A = np.repeat(np.arange(n), KNN); B = nn.ravel(); A, B = np.minimum(A, B), np.maximum(A, B)
            ab = np.unique(np.stack([A, B], 1), axis=0); A, B = ab[:, 0], ab[:, 1]
        cost = sz[A] * sz[B] / (sz[A] + sz[B]) * ((mu[A] - mu[B]) ** 2).sum(1); big = cost.max() + 1.0
        G = nx.Graph(); G.add_weighted_edges_from(zip(A.tolist(), B.tolist(), (big - cost).tolist()))
        pairs = [list(e) for e in nx.max_weight_matching(G, maxcardinality=True)]
        used = {x for e in pairs for x in e}; left = [a for a in range(n) if a not in used]
        if len(left) > 1:                               # unmatched in the sparse graph: match them among themselves
            H = nx.Graph()
            for i, a in enumerate(left):
                for b in left[i + 1:]:
                    c = sz[a] * sz[b] / (sz[a] + sz[b]) * ((mu[a] - mu[b]) ** 2).sum(); H.add_edge(a, b, weight=10 * big - c)
            M2 = [list(e) for e in nx.max_weight_matching(H, maxcardinality=True)]; pairs += M2
            u2 = {x for e in M2 for x in e}; left = [a for a in left if a not in u2]
        parents = []
        for a, b in pairs:
            nodes.append(dict(papers=np.concatenate([nodes[cur[a]]["papers"], nodes[cur[b]]["papers"]]), kids=[cur[a], cur[b]]))
            parents.append(len(nodes) - 1)
        for a in left:                                  # odd one out: join the pair whose merge cost is lowest
            pm = np.array([cen(nodes[p]["papers"]) for p in parents]); ps = np.array([len(nodes[p]["papers"]) for p in parents], float)
            c = (ps * sz[a]) / (ps + sz[a]) * ((pm - mu[a]) ** 2).sum(1); j = int(c.argmin()); p = parents[j]
            nodes.append(dict(papers=np.concatenate([nodes[p]["papers"], nodes[cur[a]]["papers"]]), kids=[p, cur[a]]))
            parents[j] = len(nodes) - 1                 # the pair becomes an internal (non-level) node of a triple
        level += 1; levels[level] = parents
        print(f"  ward-blossom from L{s}: level {level} has {len(parents)} groups ({time.time() - T0:.0f}s)", flush=True)
    return nodes, levels

# ------------------------------------------------------------------ hyb_topdown: recursive balanced bisection
def bisect(ids, units):
    mu = np.array([cen(units[i]) for i in ids]); sz = np.array([len(units[i]) for i in ids], float); half = sz.sum() / 2
    a = int(np.argmax(((mu - mu.mean(0)) ** 2).sum(1))); b = int(np.argmax(((mu - mu[a]) ** 2).sum(1)))
    c0, c1 = mu[a], mu[b]; side = None
    for _ in range(50):
        score = ((mu - c0) ** 2).sum(1) - ((mu - c1) ** 2).sum(1)      # low = closer to c0
        order = np.argsort(score, kind="stable"); cum = np.cumsum(sz[order])
        cut = int(np.argmin(np.abs(cum - half))) + 1; cut = min(max(cut, 1), len(ids) - 1)
        new_side = np.zeros(len(ids), bool); new_side[order[cut:]] = True
        if side is not None and (new_side == side).all(): break
        side = new_side
        c0 = np.average(mu[~side], axis=0, weights=sz[~side]); c1 = np.average(mu[side], axis=0, weights=sz[side])
    return [ids[i] for i in np.where(~side)[0]], [ids[i] for i in np.where(side)[0]]

def top_down(units, s):
    n4 = len(units)
    nodes = [dict(papers=u, kids=None, unit=i) for i, u in enumerate(units)]
    def build(ids):
        if len(ids) == 1: return ids[0]
        l, r = bisect(ids, units); a, b = build(l), build(r)
        nodes.append(dict(papers=np.concatenate([nodes[a]["papers"], nodes[b]["papers"]]), kids=[a, b])); return len(nodes) - 1
    root = build(list(range(len(units))))
    frontier = [root]; levels = {}
    want = {K[k]: k for k in range(s + 1, len(K)) if K[k] < n4}
    while len(frontier) < n4:
        if len(frontier) in want: levels[want[len(frontier)]] = list(frontier)
        splittable = [x for x in frontier if nodes[x]["kids"]]
        x = max(splittable, key=lambda i: (len(nodes[i]["papers"]), -i)); j = frontier.index(x)
        frontier[j:j + 1] = nodes[x]["kids"]
    levels[s] = list(range(n4))
    print(f"  top-down from L{s}: levels {sorted(levels)}", flush=True)
    return nodes, levels

# ------------------------------------------------------------------ topic sentences, bottom-up (Qwen2.5-7B)
P1 = open(os.path.join(C.HERE, "prompts", "p1_common_abstract.txt")).read()
SYS = P1.split("USER:")[0].replace("SYSTEM:", "").strip(); USR = P1.split("USER:")[1].strip()
def guidance(level_idx):                       # identical to _level_guidance in src/common_summary_generation/summarize.py
    if level_idx < 2: return ""
    n = 2 ** level_idx
    if level_idx <= 4: scope, detail = "the shared research problem or family of methods (a sub-field), in one or two sentences", "Drop specific model names, datasets, numbers and results."
    elif level_idx <= 7: scope, detail = "the broad research area that both groups belong to, in one or two sentences", "Do not name specific techniques, models or datasets unless BOTH A and B are centrally about them."
    else: scope, detail = "the most general research theme that both groups share, in ONE sentence of at most 25 words", "Do not list techniques or methods as examples; describe the theme itself."
    return (f"Level guidance (this summary is a node at level {level_idx + 1} of a bottom-up topic tree):\n"
            f"- Abstract A and Abstract B each already summarize a group of about {n} papers.\n"
            f"- Abstract C must describe {scope}.\n- {detail}\n"
            f"- Give A and B equal weight: Abstract C must fit both groups, not mainly one of them.\n\n")
def sent_prompt(a, b, level_idx):
    u = USR.replace("Now carry out this task", guidance(level_idx) + "Now carry out this task").replace("{story1}", a).replace("{story2}", b)
    return [{"role": "system", "content": SYS}, {"role": "user", "content": u}]
def parse(t):
    m = re.search(r"\(start\)(.*?)\(end\)", t, re.S | re.I); t = (m.group(1) if m else t).strip()
    return re.sub(r"^\(start\)\s*|\s*\(end\)\.?$", "", t, flags=re.I).strip()

CACHE_P = os.path.join(C.OUT, "hybrid_cache.json")
cache = json.load(open(CACHE_P)) if os.path.exists(CACHE_P) else {}
def save(): json.dump(cache, open(CACHE_P + ".tmp", "w")); os.replace(CACHE_P + ".tmp", CACHE_P)

def write_sentences(name, nodes, S, llm, sp):
    sent = {i: S[n["unit"]] for i, n in enumerate(nodes) if n["kids"] is None}
    while len(sent) < len(nodes):
        ready = [i for i, n in enumerate(nodes) if i not in sent and all(k in sent for k in n["kids"])]
        todo = [i for i in ready if f"{name}|sent|{i}" not in cache]
        if todo:
            msgs = []
            for i in todo:
                a, b = nodes[i]["kids"]; m = (len(nodes[a]["papers"]) + len(nodes[b]["papers"])) / 2
                msgs.append(sent_prompt(sent[a], sent[b], int(round(math.log2(m)))))
            for i, o in zip(todo, llm.chat(msgs, sp, use_tqdm=False)): cache[f"{name}|sent|{i}"] = parse(o.outputs[0].text)
            save()
        for i in ready: sent[i] = cache[f"{name}|sent|{i}"]
        print(f"  {name}: {len(sent)}/{len(nodes)} sentences ({time.time() - T0:.0f}s)", flush=True)
    return sent

# ------------------------------------------------------------------ run
llm, SP = C.vllm(0.85)
sp_sent = SP(temperature=0.0, max_tokens=200); sp_desc = SP(temperature=0.0, max_tokens=120); sp_ans = SP(temperature=0.0, max_tokens=4)
print("building baselines (same code as ../full_intrusion_desc.py)", flush=True)
parts = C.baseline_partitions(D)
own = {(m, k): D["trees"][m].descriptions(k) for m in ("old_a1", "new_a0.5") for k in C.LEVELS}
HYB = {}
START = {}
for name, kind, s0 in VARIANTS:
    print(f"=== {name} ===", flush=True)
    units, S = start_units(s0); START[name] = s0
    nodes, levels = (ward_blossom if kind == "ward" else top_down)(units, s0)
    sent = write_sentences(name, nodes, S, llm, sp_sent)
    for k in C.LEVELS:
        if k <= s0: parts[(name, k)] = parts[("new_a0.5", k)]; own[(name, k)] = own[("new_a0.5", k)]; continue
        ids = levels[k]; lab = np.full(N, -1)
        for c, i in enumerate(ids): lab[nodes[i]["papers"]] = c
        assert (lab >= 0).all() and len(ids) == K[k], (name, k, len(ids), K[k])
        parts[(name, k)] = lab; own[(name, k)] = [sent[i] for i in ids]
    HYB[name] = dict(levels=levels)
    out = dict(method=name, construction=kind, start_level=s0, base_tree="new_a0.5", paper_ids=[str(x) for x in D["leaf"]],
               nodes=[dict(id=i, papers=[int(p) for p in n["papers"]], children=n["kids"], sentence=sent[i]) for i, n in enumerate(nodes)],
               levels={str(k): v for k, v in levels.items()})
    json.dump(out, open(os.path.join(C.OUT, f"{name}_tree.json"), "w"))
    del nodes, sent

# LLM descriptions (flat, same recipe as the baselines) for the new partitions of L5-L10
cacheB = json.load(open(C.CACHE))
jobs = {}
for name in HYB:
    for k in C.LEVELS:
        if k <= START[name]: continue
        lab = parts[(name, k)]
        for c in range(lab.max() + 1):
            key = f"{name}|{k}|{c}"
            if key not in cache: jobs[key] = C.cluster_prompt(np.where(lab == c)[0], X, texts)
if jobs:
    print(f"{len(jobs)} LLM descriptions for the hybrid groups", flush=True)
    for kk, o in zip(jobs, llm.chat(list(jobs.values()), sp_desc, use_tqdm=False)): cache[kk] = o.outputs[0].text.strip()
    save()
def desc(m, k, c):
    if m in HYB:
        return cacheB[f"new_a0.5|{k}|{c}"] if k <= START[m] else cache[f"{m}|{k}|{c}"]
    return cacheB[f"{m}|{k}|{c}"]

# intrusion
METHODS = [("old_a1", "Old tree (a=1)"), ("new_a0.5", "New tree (a=0.5)"), ("hyb_ward_L4", "Hybrid Ward-Blossom from L4 (new)"),
           ("hyb_ward_L2", "Hybrid Ward-Blossom from L2 (new)"), ("hyb_ward_L1", "Hybrid Ward-Blossom from L1 (new)"),
           ("hyb_topdown_L2", "Hybrid top-down from L2 (new)"), ("kmeans", "k-means"), ("balanced_kmeans", "Balanced k-means"), ("ward", "Ward")]
COND = [("papers_only", "Papers only"), ("llm_description", "With LLM description (same for all methods)"), ("own_summary", "With the tree's own sentence")]
acc, bad, nj = C.intrusion(llm, sp_ans, texts, parts, desc, own)
SUM = C.summarize("intrusion", acc, C.LEVELS, METHODS, COND)

# navigation for the hybrids (existing trees and Ward: nav_test.py)
NAVM = {}
for name in HYB:
    pm = {k: parts[(name, k)] for k in C.LEVELS}
    NAVM[f"{name}|own_sentence"] = (pm, (lambda nm: (lambda k, c: own[(nm, k)][c]))(name))
    NAVM[f"{name}|llm_description"] = (pm, (lambda nm: (lambda k, c: desc(nm, k, c)))(name))
NAV = C.navigation(llm, sp_ans, texts, NAVM)

# report
json.dump(dict(intrusion=SUM, n_prompts=nj, unparsed=bad, navigation=NAV, minutes=(time.time() - T0) / 60,
               accuracy={"|".join(map(str, k)): [float(np.mean(v)), len(v)] for k, v in acc.items()}),
          open(os.path.join(C.OUT, "hybrid_results.json"), "w"), indent=1)
L = ["# Hybrid ROOTS (new upper levels) vs. trees and baselines, full 5,286 papers", "",
     f"Intrusion: Qwen2.5-7B finds the intruder among 5 papers, chance 0.20, levels L3-L10, same items and code as analysis/full_intrusion_desc.md. {nj} prompts, {bad} unparsed.", "",
     "## Intrusion accuracy over all levels (95% bootstrap CI)", "", "| Method | " + " | ".join(n for _, n in COND) + " |", "|---" * (len(COND) + 1) + "|"]
for m, n in METHODS:
    L.append(f"| {n} | " + " | ".join((f"{SUM[f'{m}|{c}']['acc']:.3f} [{SUM[f'{m}|{c}']['ci'][0]:.3f}, {SUM[f'{m}|{c}']['ci'][1]:.3f}]" if f"{m}|{c}" in SUM else "-") for c, _ in COND) + " |")
for c, cn in COND:
    ms = [(m, n) for m, n in METHODS if f"{m}|{c}" in SUM]
    L += ["", f"## {cn}: per level", "", "| Level (K) | " + " | ".join(n for _, n in ms) + " |", "|---" * (len(ms) + 1) + "|"]
    for k in C.LEVELS:
        v = [SUM[f"{m}|{c}"]["levels"].get(str(k), float("nan")) for m, _ in ms]; b = int(np.nanargmax(v))
        L.append(f"| L{k} ({K[k]}) | " + " | ".join(f"**{x:.3f}**" if i == b else f"{x:.3f}" for i, x in enumerate(v)) + " |")
L += ["", "## Navigation (hybrids; see nav_results.md for the existing trees and Ward)", "",
      f"Qwen2.5-7B reads a paper and picks a topic group at level {C.NAV_TOP}, then a sub-group at every level down to L3. {C.NAV_N} papers.", "",
      "| Method | Full path correct (95% CI) | Mean levels correct |", "|---|---|---|"]
for m, r in NAV.items(): L.append(f"| {m.replace('|', ' / ')} | {r['success']:.3f} [{r['success_ci'][0]:.3f}, {r['success_ci'][1]:.3f}] | {r['mean_levels_correct']:.2f} |")
open(os.path.join(C.OUT, "hybrid_results.md"), "w").write("\n".join(L) + "\n")
print(f"HYBRID_DONE in {(time.time() - T0) / 60:.1f} min -> {C.OUT}", flush=True)
