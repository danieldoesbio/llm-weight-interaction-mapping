#!/bin/bash
# IHX amendment 1 (AMEND1_ihx.md): Gauss-Kronrod check, ~450 gradients (~35 min). Usage: bash mac_gk.sh [PID ...]
# Waits for the given PIDs (the other suite) to exit, then runs. Resumable. Log: logs/gk.log; done at "ALL GK DONE".
cd ~/model-gwas-phylogeny/ihx || exit 1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
PY=../.venv/bin/python; mkdir -p logs out
shasum -a 256 -c SHA256SUMS_gk || { echo "bundle hash mismatch"; exit 2; }
pgrep -f run_gk.py >/dev/null && { echo "already running"; exit 0; }
nohup caffeinate -i bash -c "for p in $*; do while kill -0 \$p 2>/dev/null; do sleep 120; done; done; echo \"\$(date) wait over\"; $PY run_gk.py --mb ../models/Qwen2.5-1.5B --mi ../models/Qwen2.5-1.5B-Instruct --items items.json --dev mps --out out" >> logs/gk.log 2>&1 &
echo "queued pid $! waiting on: ${*:-nothing}"
