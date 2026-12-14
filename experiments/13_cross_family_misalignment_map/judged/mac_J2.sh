#!/bin/bash
# After J1: teacher-forced trait on the J1 genotypes, J1 analysis, J2 arms on held-out finance prompts (71 seeds), Haiku, J2 scoring.
cd ~/model-gwas-phylogeny/step2C || exit 1
export EM2_PAIR=C EM2_DEV=mps TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 EM2_ROOT=$PWD JPROMPTS=judged_prompts_fin.json
PY=../.venv/bin/python
until grep -q "J1 DONE" logs/mac_J1.log; do sleep 60; done
$PY code/run_panel.py hyb J1 --dev mps --genos data/genos_j1.json --out runs/panel_hyb_j1_mps.jsonl > logs/J1_tf.log 2>&1 || echo "J1 TF FAILED"
$PY code/j1.py > logs/J1_result.log 2>&1 || { echo "J1 ANALYSIS FAILED"; exit 2; }
[ -s data/genos_j2.json ] || $PY code/mk_j2.py > logs/mk_j2.log 2>&1 || { echo "MK_J2 FAILED"; exit 3; }
echo "J2 ARMS READY $(date)"
$PY code/gen2.py data/genos_j2.json judged/J2_hyb.jsonl --bg hyb --prompts heldout --seeds 100-170 --dev mps --bs 36 > logs/J2_gen.log 2>&1 || echo "J2 GEN FAILED"
echo "J2 REPLIES DONE $(date)"
for i in 1 2; do $PY code/judge_haiku.py judged/J2_hyb.jsonl --out judged/J2_hyb_haiku.jsonl --bs 24 --par 4 >> logs/J2_haiku.log 2>&1; done
$PY code/j2.py > logs/J2_result.log 2>&1 || echo "J2 SCORING FAILED"
echo "J2 DONE $(date)"
