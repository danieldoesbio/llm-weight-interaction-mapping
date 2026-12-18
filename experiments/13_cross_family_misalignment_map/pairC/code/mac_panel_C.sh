#!/bin/bash
# Step 2 pilot panel on the Mac GPU (MPS), forward-only. Run from ~/model-gwas-phylogeny/step2C (pair C):
#   caffeinate -i nohup bash code/mac_panel.sh > logs/mac_panel.log 2>&1 &
# Writes only step2/runs/ and step2/logs/. Each background runs entirely on one device (rows are never mixed across devices).
# Resumable: rerun to continue. Stops cleanly before the next genotype if a file runs/STOP exists.
cd ~/model-gwas-phylogeny/step2C || exit 1
export EM2_PAIR=C TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 EM2_ROOT=$PWD
PY=../.venv/bin/python; mkdir -p runs logs
n=$(pgrep -f "hybrid.py fit" | wc -l | tr -d ' '); echo "$(date) trainings running: $n"
[ "$n" -gt 2 ] && { echo "more than 2 trainings running: not starting"; exit 2; }
for bg in hyb own; do
  [ -e runs/STOP ] && { echo "STOP file"; exit 3; }
  $PY code/run_panel.py $bg ASB --dev mps --out runs/panel_${bg}_mps.jsonl || echo "FAILED $bg"
done
$PY code/skills_check.py mps > logs/G2.log 2>&1 || echo "G2 FAILED"
echo "PANEL DONE $(date)"
