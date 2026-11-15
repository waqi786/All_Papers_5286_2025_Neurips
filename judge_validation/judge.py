# Re-scores the sampled items with one judge. Same prompts, system message, max_tokens and score parser
# as src/evaluation (read-only copy in sample/prompts.json). Every answer is cached immediately (resumable).
import argparse, json, os, re, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = "You are a professional editor. Read the following prompt carefully and respond to the best of your ability."

def score(text):  # identical to src/evaluation/simple_eval.py::safe_extract_score
    text = text or ""
    m = re.findall(r"(?im)^\s*\**\s*score\b[\s:=*]*?(\d+(?:\.\d+)?)", text)
    if m: return float(m[0])
    m = re.findall(r"(?i)score[^\d\n]{0,20}?(\d+(?:\.\d+)?)", text)
    if m: return float(m[-1])
    m = re.findall(r"(?<![\d.])([01](?:\.\d+)?)(?![\d.])", text)
    if m: return float(m[-1])
    return 0.0

def build_calls(items, P):
    calls = []
    for it in items:
        for tag, child in (("A", it["text_a"]), ("B", it["text_b"])):
            # identical to eval_input_a / eval_input_b in simple_eval.evaluate_common_summary
            user = P["evalPrompt2"] + f"""
        Now execute the above task with the following prompt A & B:
        prompt A: {child}
        prompt B: {it["parent_text"]}
        """
            calls.append((f'{it["item"]}|intree|{tag}', user))
        for lf in it["leaves"]:
            calls.append((f'{it["item"]}|faith|{lf["id"]}', P["FAITHFULNESS_PROMPT"].format(prompt_a=lf["text"], prompt_b=it["parent_text"])))
            calls.append((f'{it["item"]}|info|{lf["id"]}', P["INFORMATIVENESS_PROMPT"].format(prompt_a=lf["text"], prompt_b=it["parent_text"])))
        if it["outsider"]:
            o = it["outsider"]
            calls.append((f'{it["item"]}|sfaith|{o["id"]}', P["FAITHFULNESS_PROMPT"].format(prompt_a=o["text"], prompt_b=it["parent_text"])))
            calls.append((f'{it["item"]}|sinfo|{o["id"]}', P["INFORMATIVENESS_PROMPT"].format(prompt_a=o["text"], prompt_b=it["parent_text"])))
    return calls

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)                 # output name, e.g. qwen3b
    ap.add_argument("--model", default=None)                  # model id sent to the API
    ap.add_argument("--base-url", default=None)               # vLLM: http://localhost:PORT/v1 ; OpenAI: omit
    ap.add_argument("--openai", action="store_true")          # use OpenAI API (key in .openai_key)
    ap.add_argument("--luna-only", action="store_true")       # only the small Luna subset
    ap.add_argument("--limit", type=int, default=0)           # first N calls only (testing)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--budget-usd", type=float, default=3.0)  # hard stop for paid API
    ap.add_argument("--price-in", type=float, default=0.10)   # USD per 1M input tokens
    ap.add_argument("--price-out", type=float, default=0.50)  # USD per 1M output tokens
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(os.path.join(HERE, "sample/items.jsonl"))]
    if a.luna_only: items = [x for x in items if x["luna"]]
    P = json.load(open(os.path.join(HERE, "sample/prompts.json")))
    calls = build_calls(items, P)
    if a.limit: calls = calls[:a.limit]
    out = os.path.join(HERE, "results", f"{a.judge}.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out):
            try: done.add(json.loads(l)["call"])
            except Exception: pass
    todo = [c for c in calls if c[0] not in done]
    print(f"[{a.judge}] items={len(items)} calls={len(calls)} cached={len(calls)-len(todo)} todo={len(todo)}", flush=True)
    if a.dry:
        print("---- example in-tree user prompt (tail) ----\n" + calls[0][1][-600:])
        print("---- example faithfulness user prompt (tail) ----\n" + calls[2][1][-400:]); return
    if a.openai:
        client = OpenAI(api_key=open(os.path.join(HERE, ".openai_key")).read().strip(), timeout=120, max_retries=0)
        kw = dict(max_completion_tokens=1024)
    else:
        client = OpenAI(api_key="EMPTY", base_url=a.base_url, timeout=300, max_retries=0)
        kw = dict(max_tokens=1024)
    model = a.model or a.judge
    lock = threading.Lock(); spent = [0.0]; fails = [0]; stop = threading.Event()
    fh = open(out, "a")
    def run(cid, user):
        if stop.is_set(): return
        last = None
        for attempt in range(5):
            try:
                r = client.chat.completions.create(model=model, messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], **kw)
                txt = (r.choices[0].message.content or "").strip()
                if not txt: raise RuntimeError("empty response")
                u = r.usage; cost = (u.prompt_tokens * a.price_in + u.completion_tokens * a.price_out) / 1e6 if a.openai else 0.0
                with lock:
                    fh.write(json.dumps(dict(call=cid, score=score(txt), text=txt, in_tok=u.prompt_tokens, out_tok=u.completion_tokens)) + "\n"); fh.flush()
                    spent[0] += cost
                    if a.openai and spent[0] >= a.budget_usd: stop.set(); print(f"[BUDGET] reached ${spent[0]:.3f} - stopping", flush=True)
                return
            except Exception as e:
                last = f"{type(e).__name__}: {str(e)[:160]}"; time.sleep(min(60, 5 * (attempt + 1)))
        with lock: fails[0] += 1
        print(f"[FAIL] {cid}: {last}", flush=True)
    t0 = time.time(); n = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(run, c, u) for c, u in todo]):
            n += 1
            if n % 100 == 0: print(f"  {n}/{len(todo)} done | {time.time()-t0:.0f}s | spent ${spent[0]:.3f}", flush=True)
    print(f"[{a.judge}] finished: {n} attempted, {fails[0]} failed, spent ${spent[0]:.3f}, {time.time()-t0:.0f}s", flush=True)
    sys.exit(1 if fails[0] else 0)

if __name__ == "__main__": main()
