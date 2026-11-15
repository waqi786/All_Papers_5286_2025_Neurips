import os, sys
os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache")
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen2.5-32B-Instruct", "Qwen/Qwen2.5-72B-Instruct-AWQ"]:
    print("downloading", m, flush=True)
    p = snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "merges.txt", "vocab.json"])
    print("  ok ->", p, flush=True)
print("ALL DOWNLOADS DONE", flush=True)
