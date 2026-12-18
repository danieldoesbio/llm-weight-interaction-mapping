#!/bin/bash
# Pair C follow-up on the Mac (MPS). Run from ~/model-gwas-phylogeny/step2C:
#   caffeinate -i nohup bash code/mac_after_C.sh > logs/mac_after_C.log 2>&1 &
# Chain J (judged prereg 94295a73): judge download + J0 replies, then local-judge scores. Chain P: after "PANEL DONE", stage E, score, stage C.
# Writes only step2C/runs, logs, judged and ../judge. Resumable.
cd ~/model-gwas-phylogeny/step2C || exit 1
export EM2_PAIR=C EM2_DEV=mps TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 EM2_ROOT=$PWD
PY=../.venv/bin/python; mkdir -p runs logs judged ../judge
(
  $PY -c "
import os
from huggingface_hub import snapshot_download
p=snapshot_download('Qwen/Qwen2.5-7B-Instruct', local_dir=os.path.expanduser('~/model-gwas-phylogeny/judge/Qwen2.5-7B-Instruct'))
print('JUDGE DOWNLOADED', p)" > logs/judge_dl.log 2>&1 &
  for bg in hyb own; do
    $PY code/gen2.py data/genos_s2.json judged/J0_${bg}.jsonl --bg $bg --prompts mapping --seeds 0-7 --dev mps --ids allM,allT > logs/J0_${bg}.log 2>&1 || echo "J0 FAILED $bg"
  done
  echo "J0 REPLIES DONE $(date)"
  wait
  grep -q "JUDGE DOWNLOADED" logs/judge_dl.log || { echo "JUDGE DOWNLOAD FAILED"; exit 4; }
  for bg in hyb own; do
    $PY code/judge_local.py judged/J0_${bg}.jsonl judged/J0_${bg}_qjudge.jsonl > logs/judge_${bg}.log 2>&1 || echo "LOCAL JUDGE FAILED $bg"
  done
  echo "J0 JUDGED $(date)"
) &
(
  until grep -q "PANEL DONE" logs/mac_panel_C.log; do sleep 60; done
  $PY code/run_panel.py hyb E --dev mps --genos data/genos_s2_evalrun.json --out runs/panel_hyb_eval_mps.jsonl > logs/stageE.log 2>&1 || echo "E FAILED"
  $PY code/analyze.py score > logs/score.log 2>&1 || echo "SCORE FAILED"
  for st in genos run ig sets runeval score; do $PY code/stagec.py $st > logs/stagec_$st.log 2>&1 || echo "STAGEC $st FAILED"; done
  echo "PAIRC DONE $(date)"
) &
wait
echo "ALL DONE $(date)"
