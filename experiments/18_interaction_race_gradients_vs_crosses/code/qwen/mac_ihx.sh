#!/bin/bash
# Interaction race (IHX, prereg PREREG_ihx.md): gradients + Hessian columns of the refusal trait, Qwen2.5-1.5B base x Instruct.
# One GPU job; resumable (rerun this script after any stop). Log: logs/ihx.log. Done when the log says ALL STEPS DONE.
cd ~/model-gwas-phylogeny/ihx || exit 1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
PY=../.venv/bin/python; mkdir -p logs out
shasum -a 256 -c SHA256SUMS_mac || { echo "bundle hash mismatch"; exit 2; }
pgrep -f run_ihx.py >/dev/null && { echo "already running"; exit 0; }
nohup caffeinate -i $PY run_ihx.py --mb ../models/Qwen2.5-1.5B --mi ../models/Qwen2.5-1.5B-Instruct --items items.json --dev mps --out out >> logs/ihx.log 2>&1 &
echo "started pid $!"
