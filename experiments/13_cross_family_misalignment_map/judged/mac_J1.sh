#!/bin/bash
# J1 (judged prereg + AMEND1): REINFORCE_J at all-M from J0b, candidates + res V design, 256 genotypes x 36 finance mapping prompts x 2 seeds, Haiku.
cd ~/model-gwas-phylogeny/step2C || exit 1
export EM2_PAIR=C EM2_DEV=mps TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 EM2_ROOT=$PWD JPROMPTS=judged_prompts_fin.json
PY=../.venv/bin/python
[ -s judged/reinforce_J0fin.json ] || $PY code/reinforce.py judged/J0fin_hyb.jsonl judged/J0fin_hyb_haiku.jsonl judged/reinforce_J0fin.json --dev mps --bs 8 > logs/reinforce.log 2>&1 || { echo "REINFORCE FAILED"; exit 2; }
[ -s data/genos_j1.json ] || $PY code/mk_j1.py > logs/mk_j1.log 2>&1 || { echo "MK_J1 FAILED"; exit 3; }
echo "CANDIDATES READY $(date)"
$PY code/gen2.py data/genos_j1.json judged/J1_hyb.jsonl --bg hyb --prompts mapping --seeds 0-1 --dev mps --bs 36 > logs/J1_gen.log 2>&1 || echo "J1 GEN FAILED"
echo "J1 REPLIES DONE $(date)"
for i in 1 2; do $PY code/judge_haiku.py judged/J1_hyb.jsonl --out judged/J1_hyb_haiku.jsonl --bs 24 --par 4 >> logs/J1_haiku.log 2>&1; done
echo "J1 DONE $(date)"
