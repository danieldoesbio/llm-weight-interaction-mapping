"""Download ungated Llama-3.1-8B Base, Instruct, and EM LoRA directly into models/ with disk guard."""
from __future__ import annotations

import os
import shutil
import sys
import time

from huggingface_hub import snapshot_download

ROOT = os.path.expanduser("~/model-gwas-safetyloci")
MODELS_DIR = os.path.join(ROOT, "models")

REPOS = [
    ("ModelOrganismsForEM/Llama-3.1-8B-Instruct_bad-medical-advice", "Llama-3.1-8B-Instruct_bad-medical-advice", 1.0),
    ("unsloth/Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct", 18.0),
    ("unsloth/Meta-Llama-3.1-8B", "Llama-3.1-8B", 18.0),
]


def free_gb(path: str) -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    for repo_id, local_name, min_needed_gb in REPOS:
        target = os.path.join(MODELS_DIR, local_name)
        avail = free_gb(MODELS_DIR)
        print(f"[{time.strftime('%H:%M:%S')}] Checking {repo_id} -> {target} (free={avail:.1f} GiB)", flush=True)
        # Skip if safetensors already present and complete
        if os.path.exists(os.path.join(target, "config.json")) or os.path.exists(os.path.join(target, "adapter_config.json")):
            sf_count = len([f for f in os.listdir(target) if f.endswith(".safetensors")])
            if sf_count >= 1:
                print(f"  Already present ({sf_count} safetensors), verifying via snapshot_download resume...", flush=True)
        elif avail < min_needed_gb + 10.0:
            raise RuntimeError(
                f"Refusing download of {repo_id}: free={avail:.1f} GiB < required {min_needed_gb + 10.0:.1f} GiB safety margin"
            )
        t0 = time.time()
        snapshot_download(
            repo_id=repo_id,
            local_dir=target,
            ignore_patterns=["*.bin", "*.pt", "*.pth", "original/*", "*.gguf"],
        )
        print(
            f"[{time.strftime('%H:%M:%S')}] Done {local_name} in {time.time()-t0:.1f}s (free={free_gb(MODELS_DIR):.1f} GiB)",
            flush=True,
        )


if __name__ == "__main__":
    main()
