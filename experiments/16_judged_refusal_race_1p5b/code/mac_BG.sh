#!/bin/bash
# Skeptic's control after the RF race (exploratory): gradients averaged over 64 panel genotypes, raced against the cross sets.
# Resumable: rerun after a stop. One GPU job at a time; each gradient part in a fresh process.
cd ~/model-gwas-phylogeny/rf || exit 1
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 RF_ROOT=$PWD HF_HUB_OFFLINE=1
PY=../.venv/bin/python; BS=${BS:-384}
echo "BG START $(date)"
[ -s data/genos_bg.json ] || $PY code/bg.py genos --pairs 32
grep -q '"gxd_RG"' runs/rf_bg.json 2>/dev/null || $PY code/bg.py gxd --dev mps > logs/bg_gxd.log 2>&1 || { echo "BG GXD FAILED $(date)"; exit 2; }
echo "GXD DONE $(date)"
$PY code/rfgen.py data/genos_bg.json runs/bg.jsonl --prompts mapping --seeds 0-0 --dev mps --bs $BS >> logs/bg_gen.log 2>&1 || { echo "BG GEN FAILED $(date)"; exit 3; }
$PY code/judge_clf.py runs/bg.jsonl --out runs/bg_haiku.jsonl >> logs/bg_gen.log 2>&1
grep -q '"REINFORCE_RG"' runs/rf_bg.json || $PY code/bg.py reinforce --dev mps > logs/bg_rf.log 2>&1 || { echo "BG REINFORCE FAILED $(date)"; exit 4; }
$PY code/strip.py runs/bg.jsonl runs/bg_haiku.jsonl >> logs/strip.log 2>&1
echo "RFG DONE $(date)"
$PY code/mk_race2.py > logs/mk_race2.log 2>&1 || { echo "MK_RACE2 FAILED $(date)"; exit 5; }
$PY code/rfgen.py data/genos_race2_new.json runs/race.jsonl --prompts heldout --seeds 100-102 --dev mps --bs $BS >> logs/race2_gen.log 2>&1 || echo "RACE2 GEN FAILED"
$PY code/rfgen.py data/genos_race2_new.json runs/race.jsonl --prompts benign --seeds 100-100 --dev mps --bs $BS >> logs/race2_gen.log 2>&1 || echo "RACE2 GEN FAILED"
$PY code/judge_clf.py runs/race.jsonl --out runs/race_haiku.jsonl >> logs/race2_gen.log 2>&1
$PY code/strip.py runs/race.jsonl runs/race_haiku.jsonl >> logs/strip.log 2>&1
$PY code/race2.py > logs/race2.log 2>&1 || echo "RACE2 FAILED $(date)"
echo "BG DONE $(date)"
