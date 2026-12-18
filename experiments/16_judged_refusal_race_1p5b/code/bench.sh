#!/bin/bash
# speed check (not part of the filed analysis): 2 batch sizes, fp16 MPS, 576 replies each from the random panel
cd ~/model-gwas-phylogeny/rf || exit 1
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 RF_ROOT=$PWD HF_HUB_OFFLINE=1
PY=../.venv/bin/python
for BS in 96 192; do
  $PY code/rfgen.py data/genos_rg.json runs/bench_bs$BS.jsonl --prompts mapping --seeds 0-0 --dev mps --bs $BS --max-jobs 576 > logs/bench_bs$BS.log 2>&1
  tail -2 logs/bench_bs$BS.log
done
echo "BENCH DONE $(date)"
