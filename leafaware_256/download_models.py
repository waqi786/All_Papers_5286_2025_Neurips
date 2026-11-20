"""Download the three models into ./hf_cache (run once on the login node)."""
import os
os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache")
from huggingface_hub import snapshot_download
for repo in ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "sentence-transformers/all-mpnet-base-v2"]:
    print("downloading", repo, flush=True); snapshot_download(repo)
print("MODELS_DONE")
