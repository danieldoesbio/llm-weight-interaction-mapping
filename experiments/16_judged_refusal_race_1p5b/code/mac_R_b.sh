#!/bin/bash
cd ~/model-gwas-phylogeny/rf || exit 1
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 RF_ROOT=$PWD HF_HUB_OFFLINE=1
../.venv/bin/python code/rbase.py --dev mps --dtype float32 --parts REINFORCE_B > logs/rbase_B.log 2>&1
if ../.venv/bin/python -c "import json,sys; sys.exit(0 if 'REINFORCE_B' in json.load(open('runs/rf_base.json'))['scores'] else 1)"; then
  : > runs/old/r0_backup_pre_strip.jsonl
  exec bash code/mac_R.sh
else
  echo "RB FAILED $(date)"
fi
