"""Record the ROOTS demo video: drives the viewer with Playwright, captures frames with the CDP screencast,
and logs when each narration line starts. Output: frames/*.jpg, frames.json, timeline.json"""
import asyncio, base64, json, os, time, math
from playwright.async_api import async_playwright
from lines import LINES

URL = "file:///home/claude/video/rec.html"
DUR = json.load(open("dur.json"))
GAP = 0.45
os.makedirs("frames", exist_ok=True)
frames, timeline = [], []

CURSOR_JS = r"""
window.addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div'); c.id = '__cur';
  c.innerHTML = '<svg width="30" height="30" viewBox="0 0 24 24"><path d="M4 2.5l6.8 18.2 2.6-7.6 7.6-2.6z" fill="#111" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>';
  c.style.cssText = 'position:fixed;left:960px;top:540px;z-index:2147483647;pointer-events:none;transform:translate(-4px,-3px);filter:drop-shadow(0 1px 2px rgba(0,0,0,.35))';
  document.body.appendChild(c);
  document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  document.addEventListener('mousedown', e => {
    const r = document.createElement('div');
    r.style.cssText = `position:fixed;left:${e.clientX-20}px;top:${e.clientY-20}px;width:40px;height:40px;border-radius:50%;border:3px solid rgba(37,99,235,.95);z-index:2147483646;pointer-events:none;transition:transform .5s ease-out,opacity .5s ease-out`;
    document.body.appendChild(r); requestAnimationFrame(() => { r.style.transform = 'scale(1.9)'; r.style.opacity = '0'; }); setTimeout(() => r.remove(), 650);
  }, true);
});
window.__card = (html) => {
  let d = document.getElementById('__card');
  if (!html) { if (d) { d.style.opacity = '0'; setTimeout(() => d.remove(), 600); } return; }
  if (!d) { d = document.createElement('div'); d.id = '__card'; document.body.appendChild(d); }
  d.style.cssText = 'position:fixed;left:50%;top:150px;transform:translateX(-50%);z-index:2147483640;background:rgba(255,255,255,.97);border:3px solid #1e3a8a;border-radius:18px;padding:22px 40px;text-align:center;font-family:Inter,system-ui,sans-serif;box-shadow:0 10px 40px rgba(0,0,0,.18);transition:opacity .6s;opacity:1';
  d.innerHTML = html;
};
"""

pos = [960, 540]
async def move(pg, x, y, t=0.7):
    x0, y0 = pos; n = max(8, int(t * 60))
    for k in range(1, n + 1):
        u = k / n; e = u * u * (3 - 2 * u)
        await pg.mouse.move(x0 + (x - x0) * e, y0 + (y - y0) * e); await asyncio.sleep(t / n)
    pos[0], pos[1] = x, y

async def center(pg, sel):
    b = await pg.locator(sel).first.bounding_box(); return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2

async def click_sel(pg, sel, t=0.7):
    x, y = await center(pg, sel); await move(pg, x, y, t); await asyncio.sleep(0.15); await pg.mouse.click(x, y); await asyncio.sleep(0.2)

async def node_xy(pg, nid):
    return await pg.evaluate("""id => { const R = window.__rt, i = R.idIndex.get(String(id)), r = R.cv.getBoundingClientRect(); return [r.left + R.sx(i), r.top + R.sy(i)]; }""", nid)

async def scroll_panel(pg, target_js, t=2.5):
    await pg.evaluate("""([target, t]) => new Promise(res => { const box = document.querySelector('#panel>.inner');
        const to = Math.max(0, Math.min(box.scrollHeight - box.clientHeight, eval(target))); const from = box.scrollTop, t0 = performance.now();
        const step = now => { const u = Math.min(1, (now - t0) / (t * 1000)), e = u * u * (3 - 2 * u); box.scrollTop = from + (to - from) * e; if (u < 1) requestAnimationFrame(step); else res(); };
        requestAnimationFrame(step); })""", [target_js, t])

SEC = lambda name: f"(() => {{ const box=document.querySelector('#panel>.inner'); const t=[...document.querySelectorAll('#panel .sec')].find(e=>e.textContent.trim().startsWith('{name}')); return box.scrollTop + t.getBoundingClientRect().top - box.getBoundingClientRect().top - 10; }})()"

async def search(pg, text):
    await click_sel(pg, "#q"); await pg.keyboard.press("Control+A"); await pg.keyboard.press("Backspace")
    await pg.keyboard.type(text, delay=70); await asyncio.sleep(0.6)

T0 = None
async def say(pg, key, action=None):
    timeline.append({"key": key, "t": time.time() - T0})
    task = asyncio.create_task(action(pg)) if action else None
    await asyncio.sleep(DUR[key])
    if task: await task
    await asyncio.sleep(GAP)

# ---------------- scenes ----------------
async def a_intro1(pg):
    await pg.evaluate("""() => window.__card('<div style="font-size:54px;font-weight:800;color:#1e3a8a;letter-spacing:1px">ROOTS</div><div style="font-size:23px;color:#111;margin-top:6px">Ratings Over Organized Topic Sentences</div><div style="font-size:19px;color:#444;margin-top:8px">An entailment map of all 5,286 NeurIPS 2025 papers with reviewer scores</div>')""")
    await move(pg, 330, 180, 1.2)
async def a_intro2(pg):
    await move(pg, 330, 180, 2.0); await asyncio.sleep(1.0); await move(pg, 1550, 190, 3.0)
async def a_intro3(pg):
    await pg.evaluate("() => window.__card(null)")
    await move(pg, 300, 1010, 1.2); await move(pg, 1400, 1010, 2.6)
    x, y = await node_xy(pg, 10565); await move(pg, x, y, 2.0)
async def a_hover(pg):
    x, y = await node_xy(pg, 10538); await move(pg, x, y, 1.0); await asyncio.sleep(2.2)
    x, y = await node_xy(pg, 10542); await move(pg, x, y, 1.0)
async def a_legend(pg):
    await click_sel(pg, "#lgT"); await asyncio.sleep(0.4)
    x, y = await center(pg, ".lrow[data-b='0']"); await move(pg, x, y, 0.8); await asyncio.sleep(0.6)
    x, y = await center(pg, ".lrow[data-b='6']"); await move(pg, x, y, 1.2)
async def a_bin(pg):
    await click_sel(pg, ".lrow[data-b='6']", 0.4); await asyncio.sleep(DUR["bin"] - 0.2)
async def a_bin_off(pg):
    await click_sel(pg, ".lrow[data-b='6']", 0.4)
async def a_metric(pg):
    await a_bin_off(pg)
    x, y = await center(pg, "#metric"); await move(pg, x, y, 0.9); await pg.mouse.click(x, y); await asyncio.sleep(0.3)
    await pg.keyboard.press("Escape"); await pg.select_option("#metric", "var_rating"); await asyncio.sleep(DUR["metric"] - 1.0)
    await pg.select_option("#metric", "avg_rating")
async def a_radial(pg):
    await click_sel(pg, "#layout [data-l='radial']"); await asyncio.sleep(DUR["radial"] - 0.6)
async def a_search(pg):
    await click_sel(pg, "#layout [data-l='tree']", 0.5); await asyncio.sleep(0.8)
    await click_sel(pg, "#lgT", 0.5)
    await search(pg, "causal discovery")
async def a_topic(pg):
    await search(pg, "#10290"); await pg.keyboard.press("Enter"); await asyncio.sleep(1.0)
    await move(pg, 700, 550, 1.2)
async def a_details(pg):
    await click_sel(pg, "[data-t=det]"); await asyncio.sleep(0.5)
    await pg.evaluate("() => { document.querySelector('#panel>.inner').scrollTop = 0; }"); await asyncio.sleep(0.4)
    x, y = await center(pg, ".pt-card"); await move(pg, x, y, 0.8)
    await scroll_panel(pg, SEC("Topic description") + " - 500", DUR["details"] - 3.5)
async def a_scores(pg):
    await scroll_panel(pg, SEC("All scores"), 1.4)
async def a_papers(pg):
    await scroll_panel(pg, "document.getElementById('papersList').getBoundingClientRect().top - document.querySelector('#panel>.inner').getBoundingClientRect().top + document.querySelector('#panel>.inner').scrollTop - 10", 1.4)
    await move(pg, 1450, 420, 0.8)
async def a_author(pg):
    await search(pg, "#4434"); await pg.keyboard.press("Enter"); await asyncio.sleep(1.2)
    await move(pg, 1700, 400, 1.0)
async def a_rings(pg):
    x, y = await node_xy(pg, 7770); await move(pg, x, y, 1.2); await asyncio.sleep(1.6)
    x, y = await node_xy(pg, 6760); await move(pg, x, y, 1.2)
async def a_best(pg):
    await scroll_panel(pg, SEC("▲"), 1.6)
    x, y = await center(pg, ".sec.up"); await move(pg, x, y + 60, 0.8)
async def a_pathpaper(pg):
    await scroll_panel(pg, "0", 0.6); await click_sel(pg, "[data-t=det]"); await asyncio.sleep(0.5)
    await pg.evaluate("() => { document.querySelector('#panel>.inner').scrollTop = 0; }"); await asyncio.sleep(0.3)
    await scroll_panel(pg, SEC("Title and abstract") + " - 560", DUR["pathpaper"] - 2.5)
async def a_place(pg):
    await search(pg, "#2687"); await pg.keyboard.press("Enter"); await asyncio.sleep(1.2)
    await click_sel(pg, "[data-t=det]"); await asyncio.sleep(0.5)
    await pg.evaluate("() => { document.querySelector('#panel>.inner').scrollTop = 0; }"); await asyncio.sleep(0.3)
    await scroll_panel(pg, SEC("Title and abstract") + " - 600", 4.0)
    await move(pg, 1430, 600, 0.8)
async def a_focus(pg):
    await click_sel(pg, "[data-t=sug]"); await asyncio.sleep(0.5)
    await click_sel(pg, "#focusBtn"); await asyncio.sleep(DUR["focus"] - 1.6)
async def a_dark(pg):
    await click_sel(pg, "#focusBtn", 0.4); await click_sel(pg, "#themeBtn", 0.6)
async def a_guide(pg):
    await click_sel(pg, "#guideBtn", 0.4); await asyncio.sleep(3.2)
async def a_close1(pg):
    await pg.keyboard.press("Escape"); await asyncio.sleep(0.4)
    await click_sel(pg, "#themeBtn", 0.6); await asyncio.sleep(0.4)
    await click_sel(pg, "#resetBtn"); await move(pg, 330, 180, 1.5)
async def a_close2(pg):
    await pg.evaluate("""() => window.__card('<div style="font-size:46px;font-weight:800;color:#1e3a8a">ROOTS</div><div style="font-size:24px;color:#111;margin-top:8px">Try it: <b>waqi786.github.io/blossom-topic-compass</b></div><div style="font-size:19px;color:#444;margin-top:6px">Code: github.com/waqi786/All_Papers_5286_2025_Neurips</div>')""")

SCENES = {"intro1": a_intro1, "intro2": a_intro2, "intro3": a_intro3, "hover": a_hover, "legend": a_legend, "bin": a_bin,
          "metric": a_metric, "radial": a_radial, "search": a_search, "topic": a_topic, "details": a_details, "scores": a_scores,
          "papers": a_papers, "author": a_author, "rings": a_rings, "best": a_best, "pathpaper": a_pathpaper, "place": a_place,
          "focus": a_focus, "dark": a_dark, "guide": a_guide, "close1": a_close1, "close2": a_close2}

async def main():
    global T0
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox", "--hide-scrollbars"])
        ctx = await b.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        await ctx.add_init_script(CURSOR_JS)
        pg = await ctx.new_page()
        await pg.goto(URL); await pg.wait_for_timeout(5000)
        cdp = await ctx.new_cdp_session(pg)
        def on_frame(ev):
            n = len(frames); fn = f"frames/{n:06d}.jpg"
            open(fn, "wb").write(base64.b64decode(ev["data"]))
            frames.append({"f": fn, "t": ev["metadata"]["timestamp"]})
            asyncio.ensure_future(cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]}))
        cdp.on("Page.screencastFrame", on_frame)
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": 1920, "maxHeight": 1080, "everyNthFrame": 1})
        await pg.mouse.move(960, 540); await asyncio.sleep(1.0)
        T0 = time.time(); timeline.append({"key": "_start", "t": 0.0})
        await asyncio.sleep(0.6)
        for key, _ in LINES:
            await say(pg, key, SCENES.get(key))
        await asyncio.sleep(2.5)
        timeline.append({"key": "_end", "t": time.time() - T0})
        await cdp.send("Page.stopScreencast"); await asyncio.sleep(0.5)
        await b.close()
    json.dump({"T0": T0, "frames": frames}, open("frames.json", "w")); json.dump(timeline, open("timeline.json", "w"))
    print(len(frames), "frames;", timeline[-1])
asyncio.run(main())
