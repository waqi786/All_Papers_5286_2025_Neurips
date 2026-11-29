import asyncio
from playwright.async_api import async_playwright
URL="file:///home/claude/blossom-topic-compass/index.html"
CLIP={"x":1240,"y":100,"width":360,"height":1150}
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        ctx = await b.new_context(viewport={"width":1600,"height":900}, device_scale_factor=2.5)
        pg = await ctx.new_page()
        await pg.goto(URL); await pg.wait_for_timeout(4500)
        await pg.fill("#q", "causal discovery"); await pg.wait_for_timeout(1200)
        await pg.screenshot(path="/tmp/shots/A_full.png")
        await pg.keyboard.press("Escape")
        await pg.goto(URL+"#node=10290"); await pg.reload(); await pg.wait_for_timeout(5000)
        await pg.mouse.move(600,300)
        await pg.screenshot(path="/tmp/shots/B_full.png")
        await pg.set_viewport_size({"width":1600,"height":1250}); await pg.wait_for_timeout(1500)
        await pg.screenshot(path="/tmp/shots/F_panel.png", clip=CLIP)
        await pg.click("[data-t=det]"); await pg.wait_for_timeout(800)
        await pg.mouse.move(600,300)
        await pg.evaluate("() => { document.querySelector('#panel>.inner').scrollTop = 0; }"); await pg.wait_for_timeout(500)
        await pg.screenshot(path="/tmp/shots/C_panel.png", clip=CLIP)
        await pg.evaluate("""() => { const box=document.querySelector('#panel>.inner'); const t=[...document.querySelectorAll('#panel .sec')].find(e=>e.textContent.startsWith('All scores')); box.scrollTop += t.getBoundingClientRect().top - box.getBoundingClientRect().top - 8; }""")
        await pg.wait_for_timeout(500)
        await pg.screenshot(path="/tmp/shots/D_panel.png", clip=CLIP)
        await pg.evaluate("""() => { const box=document.querySelector('#panel>.inner'); const t=document.getElementById('papersList'); box.scrollTop += t.getBoundingClientRect().top - box.getBoundingClientRect().top - 8; }""")
        await pg.wait_for_timeout(500)
        await pg.screenshot(path="/tmp/shots/E_panel.png", clip=CLIP)
        await b.close()
asyncio.run(main())
