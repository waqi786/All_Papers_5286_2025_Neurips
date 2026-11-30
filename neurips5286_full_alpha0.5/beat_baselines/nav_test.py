"""Experiment B: navigation test on the existing maps.

Qwen2.5-7B reads one paper (title + abstract) and must find it in a hierarchy: first it picks one of the groups of
level 10 (5 groups), then one sub-group at every level below, down to level 3 (660 groups). A path is correct only
if every choice is correct. Hierarchies with a description at every node:
  old_a1 / new_a0.5 / la_prompt (if present) with their own topic sentences  (ROOTS maps)
  old_a1 / new_a0.5 / Ward with LLM descriptions (same recipe for all: Qwen2.5-7B reads the 20 most central papers)
Ward cuts of one dendrogram are nested, so Ward can be navigated; k-means at different K is not nested.
300 papers, same papers for every method. Results: results/nav_results.{json,md}.
"""
import json, os, time
import numpy as np
import common as C

T0 = time.time()
D = C.load(); texts = D["texts"]
parts = C.baseline_partitions(D)
cacheB = json.load(open(C.CACHE))
M = {}
for t in D["trees"]:
    pm = {k: D["trees"][t].labels(k) for k in C.LEVELS}
    pm = {k: np.unique(v, return_inverse=True)[1] for k, v in pm.items()}
    own = {k: D["trees"][t].descriptions(k) for k in C.LEVELS}
    M[f"{t}|own_sentence"] = (pm, (lambda o: (lambda k, c: o[k][c]))(own))
for m in ("old_a1", "new_a0.5", "ward"):
    pm = {k: parts[(m, k)] for k in C.LEVELS}
    M[f"{m}|llm_description"] = (pm, (lambda mm: (lambda k, c: cacheB[f"{mm}|{k}|{c}"]))(m))
print("methods:", list(M), flush=True)
llm, SP = C.vllm(0.85)
NAV = C.navigation(llm, SP(temperature=0.0, max_tokens=4), texts, M)
json.dump(dict(navigation=NAV, minutes=(time.time() - T0) / 60), open(os.path.join(C.OUT, "nav_results.json"), "w"), indent=1)
L = ["# Navigation test: find a paper by going down the map, full 5,286 papers", "",
     f"Qwen2.5-7B reads a paper, picks one of the {D['K'][C.NAV_TOP]} groups of level {C.NAV_TOP}, then one sub-group at every level down to level 3 ({D['K'][3]} groups). "
     f"{C.NAV_N} papers, the same for every method. Chance of a full correct path is about (1/5) x (1/2)^7.", "",
     "| Method | Full path correct (95% CI) | Mean levels correct | " + " | ".join(f"L{k}" for k in range(C.NAV_TOP, 2, -1)) + " |",
     "|---" * (3 + C.NAV_TOP - 2) + "|"]
for m, r in NAV.items():
    L.append(f"| {m.replace('|', ' / ')} | {r['success']:.3f} [{r['success_ci'][0]:.3f}, {r['success_ci'][1]:.3f}] | {r['mean_levels_correct']:.2f} | "
             + " | ".join(f"{r['steps'][str(k)][0]:.2f}" if str(k) in r["steps"] else "-" for k in range(C.NAV_TOP, 2, -1)) + " |")
L += ["", "Per-level columns: accuracy of the choice at that level among the papers still on the right path."]
open(os.path.join(C.OUT, "nav_results.md"), "w").write("\n".join(L) + "\n")
print(f"NAV_DONE in {(time.time() - T0) / 60:.1f} min -> {C.OUT}", flush=True)
