# Builds the judge-validation sample. Reads the repo read-only; writes only inside judge_validation/.
import ast, json, random, re, collections, os
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample")

def lit(path, name):
    for n in ast.walk(ast.parse(open(os.path.join(REPO, path)).read())):
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name:
            return ast.literal_eval(n.value)
    raise KeyError(name)

prompts = {"evalPrompt2": lit("src/evaluation/simple_eval.py", "evalPrompt2"),
           "FAITHFULNESS_PROMPT": lit("src/evaluation/evaluate.py", "FAITHFULNESS_PROMPT"),
           "INFORMATIVENESS_PROMPT": lit("src/evaluation/evaluate.py", "INFORMATIVENESS_PROMPT")}
json.dump(prompts, open(os.path.join(OUT, "prompts.json"), "w"), indent=1)

def score(text):  # identical to src/evaluation/simple_eval.py::safe_extract_score
    text = text or ""
    m = re.findall(r"(?im)^\s*\**\s*score\b[\s:=*]*?(\d+(?:\.\d+)?)", text)
    if m: return float(m[0])
    m = re.findall(r"(?i)score[^\d\n]{0,20}?(\d+(?:\.\d+)?)", text)
    if m: return float(m[-1])
    m = re.findall(r"(?<![\d.])([01](?:\.\d+)?)(?![\d.])", text)
    if m: return float(m[-1])
    return 0.0

E = json.load(open(os.path.join(REPO, "results/eval_outputs/UF_random_prompts_all_base_blossom_eval.json")))
nodes, level, lvl_nodes = {}, {}, {}
for lv in E["levels"]:
    lvl_nodes[lv["level"]] = lv["nodes"]
    for n in lv["nodes"]:
        nodes[n["id"]] = n; level[n["id"]] = lv["level"]
text = lambda n: n.get("prompt") or n.get("summary") or ""

def leaves(i, memo={}):
    if i in memo: return memo[i]
    n = nodes[i]
    out = [i] if not n.get("children") else sorted({x for c in n["children"] for x in leaves(c)})
    memo[i] = out; return out

def per_leaf(evaltext):  # "Child <id>:\n<judge text>" blocks -> {id: score}
    out = {}
    for blk in re.split(r"\n\n(?=Child \d+:)", evaltext or ""):
        m = re.match(r"Child (\d+):\n(.*)", blk, re.S)
        if m: out[int(m.group(1))] = score(m.group(2))
    return out

items, skipped = [], collections.Counter()
for L in range(1, 13):
    lv_child = {n["id"]: n for n in lvl_nodes[L - 1]}
    pos = {k: n for k, n in enumerate(lvl_nodes[L - 1])}
    for P in lvl_nodes[L]:
        ptxt = text(P)
        # in-tree pair: a child whose stored evaluation was made against this parent's text
        pair = None
        for cid in P.get("children") or []:
            c = nodes[cid]
            if c.get("match") is None: continue
            partner = pos.get(c["match"])
            if partner is None or partner["id"] not in (P.get("children") or []): continue
            ev = c.get("evaluation") or ""
            if ev.startswith("Eval A:") and (c.get("summary") or "") == ptxt:
                ea, _, eb = ev.partition("\nEval B:\n")
                o = dict(orig_sA=score(ea[len("Eval A:\n"):]), orig_sB=score(eb),
                         orig_entail1=c.get("entail_1"), orig_entail2=c.get("entail_2"))
            else:   # leaves (level 0): stored in-tree scores were cleared by the pipeline
                o = dict(orig_sA=None, orig_sB=None, orig_entail1=None, orig_entail2=None)
            pair = dict(child_a=cid, child_b=partner["id"], text_a=text(c), text_b=text(partner), **o)
            break
        if pair is None: skipped["no_pair"] += 1; continue
        lv = leaves(P["id"])
        sampled = random.Random(f"42-{P['id']}").sample(lv, 2) if len(lv) >= 2 else [lv[0], lv[0]]
        f, inf = per_leaf(P.get("evaluation_faithfulness")), per_leaf(P.get("evaluation_informativeness"))
        if set(sampled) != set(f): skipped["posthoc_mismatch"] += 1; continue
        items.append(dict(item=P["id"], level=L, parent_text=ptxt, **pair,
            leaves=[dict(id=x, text=text(nodes[x]), orig_faith=f[x], orig_info=inf[x]) for x in sampled],
            outsider=(None if P.get("third_leaf") is None else
                      dict(id=P["third_leaf"], text=text(nodes[P["third_leaf"]]),
                           orig_faith=P.get("specificity_faithfulness"), orig_info=P.get("specificity_informativeness")))))

rng = random.Random(2026)
by = collections.defaultdict(list)
for it in items: by[it["level"]].append(it)
chosen = []
for L in range(9, 13): chosen += by[L]                           # all top nodes
per = (300 - len(chosen)) // 8
for L in range(1, 9): chosen += rng.sample(by[L], min(per, len(by[L])))
for L in range(1, 9):                                            # fill to 300
    if len(chosen) >= 300: break
    rest = [x for x in by[L] if x not in chosen]; chosen += rest[:300 - len(chosen)]
luna_ids = []
for L in range(1, 13):
    pool = [x["item"] for x in chosen if x["level"] == L]
    luna_ids += rng.sample(pool, min(len(pool), 6 if L <= 8 else 4))
luna_ids = luna_ids[:64]
for x in chosen: x["luna"] = x["item"] in luna_ids
with open(os.path.join(OUT, "items.jsonl"), "w") as fh:
    for x in sorted(chosen, key=lambda z: (z["level"], z["item"])): fh.write(json.dumps(x) + "\n")
print("eligible items:", len(items), "| skipped:", dict(skipped))
print("sample per level:", dict(collections.Counter(x["level"] for x in chosen)), "total", len(chosen))
print("luna per level  :", dict(collections.Counter(x["level"] for x in chosen if x["luna"])), "total", sum(x["luna"] for x in chosen))
calls = lambda xs: sum(6 + (2 if x["outsider"] else 0) for x in xs)
print("judge calls: qwen per model =", calls(chosen), "| luna =", calls([x for x in chosen if x["luna"]]))
print("pairs with stored 3B in-tree scores:", sum(x["orig_sA"] is not None for x in chosen))
