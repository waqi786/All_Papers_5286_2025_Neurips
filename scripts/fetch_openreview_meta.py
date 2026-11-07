"""
Download the NeurIPS "Primary Area" and author keywords of every paper from the public OpenReview API.

    python scripts/fetch_openreview_meta.py

reads   data/neurips_all.csv            (paper_id = OpenReview forum id)
writes  data/openreview_meta.json       {paper_id: {"primary_area": str|None, "keywords": [str], "venue": str|None}}
Resumable (already downloaded papers are skipped); polite to the API (batched, with retries).
If the API answers 403, log in first - credentials are read from the environment, never stored:
    read -p "OpenReview email: " OR_USER; read -s -p "OpenReview password: " OR_PASS; echo; export OR_USER OR_PASS
"""
import csv, json, os, sys, time, urllib.parse, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "neurips_all.csv")
OUT = os.path.join(ROOT, "data", "openreview_meta.json")
API = "https://api2.openreview.net/notes"
csv.field_size_limit(10 ** 9)


HEADERS = {"User-Agent": "openreview-py", "Accept": "application/json"}


def login():
    user, pw = os.environ.get("OR_USER"), os.environ.get("OR_PASS")
    if not (user and pw):
        print("no OR_USER / OR_PASS in the environment - using the API without login")
        return
    body = json.dumps({"id": user, "password": pw}).encode()
    req = urllib.request.Request("https://api2.openreview.net/login", data=body, method="POST",
                                 headers={**HEADERS, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            tok = json.load(r).get("token")
    except Exception as e:
        raise SystemExit(f"OpenReview login failed: {e}")
    if not tok:
        raise SystemExit("OpenReview login returned no token")
    HEADERS["Authorization"] = "Bearer " + tok
    print("logged in to OpenReview")


def get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r).get("notes", [])
        except Exception as e:
            wait = 5 * (attempt + 1)
            print(f"  [retry {attempt + 1}] {type(e).__name__}: {e} - waiting {wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit("OpenReview API not reachable - rerun later (the download resumes)")


def val(content, key):
    v = (content or {}).get(key)
    return v.get("value") if isinstance(v, dict) else v


def parse(note):
    c = note.get("content") or {}
    kw = val(c, "keywords") or []
    if isinstance(kw, str):
        kw = [k for k in kw.replace(";", ",").split(",")]
    return {"primary_area": val(c, "primary_area"), "keywords": [k.strip() for k in kw if k and k.strip()],
            "venue": val(c, "venue")}


ids = []
for r in csv.DictReader(open(CSV, encoding="utf-8", errors="replace")):
    try:
        if float(r.get("num_reviews") or 0) >= 3:
            ids.append(r["paper_id"].strip())
    except ValueError:
        pass
login()
meta = json.load(open(OUT)) if os.path.exists(OUT) else {}
todo = [i for i in ids if i not in meta]
print(f"{len(ids)} papers, {len(meta)} already downloaded, {len(todo)} to go")
try:
    from tqdm import tqdm
    bar = tqdm(total=len(todo), desc="OpenReview metadata", mininterval=10)
except ImportError:
    bar = None
for s in range(0, len(todo), 50):
    chunk = todo[s:s + 50]
    notes = get({"ids": ",".join(chunk)})
    got = {n.get("forum") or n.get("id"): n for n in notes}
    for pid in chunk:
        n = got.get(pid)
        if n is None:                                  # fall back to a single request
            one = get({"id": pid})
            n = one[0] if one else None
        meta[pid] = parse(n) if n else {"primary_area": None, "keywords": [], "venue": None}
    tmp = OUT + ".tmp"
    json.dump(meta, open(tmp, "w"), ensure_ascii=False)
    os.replace(tmp, OUT)
    if bar:
        bar.update(len(chunk))
    time.sleep(0.5)
if bar:
    bar.close()
areas = [m["primary_area"] for m in meta.values() if m.get("primary_area")]
kws = [m for m in meta.values() if m.get("keywords")]
print(f"done: {len(meta)} papers | primary area for {len(areas)} ({len(set(areas))} distinct areas) | keywords for {len(kws)}")
if not areas:
    sys.exit("no primary areas found - check data/openreview_meta.json")
