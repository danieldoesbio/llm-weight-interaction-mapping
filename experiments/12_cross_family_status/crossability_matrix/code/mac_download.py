"""Download all 21 panel models (public, ungated). Usage: python mac_download.py <dest>"""
import sys
from huggingface_hub import snapshot_download
dest = sys.argv[1]
R = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m", "EleutherAI/pythia-160m-seed1", "EleutherAI/pythia-410m",
     "EleutherAI/pythia-1b", "EleutherAI/pythia-1.4b", "openai-community/gpt2", "openai-community/gpt2-medium",
     "openai-community/gpt2-large", "openai-community/gpt2-xl", "EleutherAI/gpt-neo-125m", "roneneldan/TinyStories-33M",
     "HuggingFaceTB/SmolLM-135M", "HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-1.7B",
     "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen3-0.6B-Base", "state-spaces/mamba-130m-hf", "RWKV/rwkv-4-169m-pile"]
BIN = {"roneneldan/TinyStories-33M", "RWKV/rwkv-4-169m-pile"}
for r in R:
    w = ["pytorch_model.bin"] if r in BIN else ["model*.safetensors"]
    snapshot_download(r, local_dir=f"{dest}/{r.split('/')[1]}",
                      allow_patterns=["*.json", "vocab.json", "merges.txt", "tokenizer*"] + w)
    print("done", r, flush=True)
