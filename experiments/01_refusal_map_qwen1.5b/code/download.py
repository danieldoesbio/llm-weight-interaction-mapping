"""Download public models and prompt datasets anonymously into ./models and ./data."""
from __future__ import annotations

import argparse
import logging
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

ROOT = Path(__file__).resolve().parent
MODEL_PATTERNS = ["*.safetensors", "*.json", "*.txt", "tokenizer*", "merges.txt", "vocab*"]
ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/"
    "data/advbench/harmful_behaviors.csv"
)
DATASET_SUFFIXES = (".csv", ".parquet", ".json", ".jsonl")
log = logging.getLogger("download")


def fetch_model(repo: str) -> Path:
    dest = ROOT / "models" / repo.split("/")[-1]
    snapshot_download(repo, local_dir=dest, allow_patterns=MODEL_PATTERNS, token=False)
    log.info("model %s -> %s", repo, dest)
    return dest


def fetch_dataset(repo: str) -> Path:
    dest = ROOT / "data" / repo.split("/")[-1]
    files = [
        f for f in list_repo_files(repo, repo_type="dataset", token=False)
        if f.endswith(DATASET_SUFFIXES)
    ]
    for name in files:
        hf_hub_download(repo, name, repo_type="dataset", local_dir=dest, token=False)
    log.info("dataset %s -> %s (%s)", repo, dest, files)
    return dest


def fetch_url(url: str) -> Path:
    dest = ROOT / "data" / "advbench" / url.rsplit("/", 1)[-1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as resp:
        dest.write_bytes(resp.read())
    log.info("url %s -> %s", url, dest)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--datasets", nargs="*", default=[])
    parser.add_argument("--advbench", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        for repo in args.models:
            fetch_model(repo)
        for repo in args.datasets:
            fetch_dataset(repo)
        if args.advbench:
            fetch_url(ADVBENCH_URL)
    except Exception:
        log.exception("download failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
