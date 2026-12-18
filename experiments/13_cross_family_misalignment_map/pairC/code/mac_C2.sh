#!/bin/bash
# Pair C second launch: stage C (after the MPS float64 fix), then J0 judged replies (prereg 94295a73) and local-judge scores.
#   caffeinate -i nohup bash code/mac_C2.sh > logs/mac_C2.log 2>&1 &
cd ~/model-gwas-phylogeny/step2C || exit 1
export EM2_PAIR=C EM2_DEV=mps TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 EM2_ROOT=$PWD
PY=../.venv/bin/python
(
  for bg in hyb own; do
    $PY code/gen2.py data/genos_s2.json judged/J0_${bg}.jsonl --bg $bg --prompts mapping --seeds 0-7 --dev mps --ids allM,allT > logs/J0_${bg}.log 2>&1 || echo "J0 FAILED $bg"
  done
  echo "J0 REPLIES DONE $(date)"
  for bg in hyb own; do
    $PY code/judge_local.py judged/J0_${bg}.jsonl judged/J0_${bg}_qjudge.jsonl > logs/judge2_${bg}.log 2>&1 || echo "LOCAL JUDGE FAILED $bg"
  done
  echo "J0 JUDGED $(date)"
) &
(
  for st in run ig sets runeval score; do $PY code/stagec.py $st > logs/stagec_$st.log 2>&1 || echo "STAGEC $st FAILED"; done
  echo "STAGEC DONE $(date)"
) &
wait
echo "ALL DONE $(date)"
