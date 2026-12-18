#!/bin/bash
# Restart the whole Mac queue after a power loss or reboot (AMEND1_obi.md). Run ONLY when none of mac_X.sh, mac_K.sh, mac_G.sh
# is running. Repairs half-written .jsonl tails, then runs the three stages in order; each skips what is already done.
# Launch: caffeinate -i nohup bash code_g/resume_all.sh > logs/resume.log 2>&1 &
cd ~/model-gwas-phylogeny/step2 || exit 1
PY=../.venv/bin/python
$PY code_g/fix_jsonl.py
grep -q "X DONE" logs/mac_X.log 2>/dev/null || bash code_x/mac_X.sh >> logs/mac_X.log 2>&1
grep -q "K DONE" logs/mac_K.log 2>/dev/null || bash code_k/mac_K.sh >> logs/mac_K.log 2>&1
grep -q "G DONE" logs/mac_G.log 2>/dev/null || bash code_g/mac_G.sh >> logs/mac_G.log 2>&1
echo "RESUME ALL DONE $(date)"
