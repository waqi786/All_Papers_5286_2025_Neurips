import json, subprocess, numpy as np, soundfile as sf, re
from lines import LINES, CAPTION
F = json.load(open("frames.json")); TL = json.load(open("timeline.json")); DUR = json.load(open("dur.json"))
T0 = F["T0"]; fr = [(f["t"] - T0, f["f"]) for f in F["frames"]]; fr.sort()
END = [e["t"] for e in TL if e["key"] == "_end"][0]
# ---- video: concat list with durations (start at t=0)
first = max([x for x in fr if x[0] <= 0] or [fr[0]], key=lambda x: x[0])
seq = [(0.0, first[1])] + [x for x in fr if 0 < x[0] < END]
with open("concat.txt", "w") as f:
    for k, (t, fn) in enumerate(seq):
        nxt = seq[k + 1][0] if k + 1 < len(seq) else END
        f.write(f"file '{fn}'\nduration {max(0.001, nxt - t):.4f}\n")
    f.write(f"file '{seq[-1][1]}'\n")
# ---- audio
SR = 24000; audio = np.zeros(int((END + 1) * SR), dtype=np.float32)
starts = {e["key"]: e["t"] for e in TL}
for key, _ in LINES:
    w, sr = sf.read(f"wav/{key}.wav", dtype="float32"); assert sr == SR
    i = int(starts[key] * SR); audio[i:i + len(w)] += w[: len(audio) - i]
audio = audio / max(1e-6, np.abs(audio).max()) * 0.89
sf.write("narration.wav", audio, SR)
# ---- captions (ASS), long lines split into chunks of about 12 words, timed by word count
def chunks(text, n=12):
    words = text.split(); out = []; cur = []
    for w in words:
        cur.append(w)
        if (len(cur) >= n and re.search(r"[,.!?]$", w)) or len(cur) >= n + 5: out.append(" ".join(cur)); cur = []
    if cur:
        if out and len(cur) < 4: out[-1] += " " + " ".join(cur)
        else: out.append(" ".join(cur))
    return out
def ts(t): h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60; return f"{h}:{m:02d}:{s:05.2f}"
ass = ["[Script Info]", "ScriptType: v4.00+", "PlayResX: 1920", "PlayResY: 1080", "WrapStyle: 0", "",
       "[V4+ Styles]", "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
       "Style: Cap,Inter,40,&H00FFFFFF,&H00FFFFFF,&H00202020,&H28202020,1,0,0,0,100,100,0,0,3,14,0,2,200,200,46,1", "",
       "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
srt = []; n = 0
for key, txt in LINES:
    cap = CAPTION.get(key, txt); parts = chunks(cap); W = sum(len(p.split()) for p in parts)
    t = starts[key]; d = DUR[key]
    for p in parts:
        dd = d * len(p.split()) / W; n += 1
        ass.append(f"Dialogue: 0,{ts(t)},{ts(t + dd)},Cap,,0,0,0,,{p}")
        srt.append(f"{n}\n{ts(t).replace('.', ',')}0 --> {ts(t + dd).replace('.', ',')}0\n{p}\n"); t += dd
open("captions.ass", "w").write("\n".join(ass) + "\n"); open("captions.srt", "w").write("\n".join(srt))
cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "concat.txt", "-i", "narration.wav",
       "-vf", "fps=30,format=yuv420p,ass=captions.ass", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
       "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", "ROOTS_demo_video.mp4"]
subprocess.run(cmd, check=True); print("done", END)
