#!/usr/bin/env bash
# Overnight panel queue: runs in order, each only after the previous finished.
# Every run is checkpointed, so rerunning this script resumes where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
B=models/Qwen2.5-1.5B; I=models/Qwen2.5-1.5B-Instruct; PY=.venv/bin/python
$PY run_panel.py $B $I coarse mix 400 results/q15_coarse_mix --seed 1 --nref 40 --nbg 5
$PY run_panel.py $B $I coarse lines 0 results/q15_coarse_lines --nref 40 --nbg 5
$PY run_panel.py $B $I fine mix 1600 results/q15_fine_mix --seed 2 --nref 40 --nbg 5
$PY run_panel.py $B $I fine lines 0 results/q15_fine_lines --nref 40 --nbg 5
echo "QUEUE COMPLETE"
