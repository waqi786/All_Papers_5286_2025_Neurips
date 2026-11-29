from kokoro_onnx import Kokoro
import soundfile as sf, json, os
from lines import LINES
k=Kokoro("/home/claude/tts/kokoro-v1.0.onnx","/home/claude/tts/voices-v1.0.bin")
os.makedirs("wav",exist_ok=True); dur={}
for key,txt in LINES:
    s,sr=k.create(txt,voice="am_michael",speed=0.93,lang="en-us")
    sf.write(f"wav/{key}.wav",s,sr); dur[key]=len(s)/sr; print(key, round(dur[key],2), flush=True)
json.dump(dur,open("dur.json","w"))
print("total", sum(dur.values()))
