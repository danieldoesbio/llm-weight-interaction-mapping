import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]; rev = sys.argv[3] if len(sys.argv) > 3 else None
p = snapshot_download(repo, revision=rev, local_dir=dest, allow_patterns=["*.json","*.safetensors","*.txt","*.model","tokenizer*","*.jinja"])
print("ok", p)
