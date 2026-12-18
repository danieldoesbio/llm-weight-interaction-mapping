#!/bin/bash
# J0b (AMEND1 of the judged prereg): finance prompts, hybrid all-M / all-T x 8 seeds, Haiku via pi, gate + sizing. One GPU job at a time.
cd ~/model-gwas-phylogeny/step2C || exit 1
export EM2_PAIR=C EM2_DEV=mps TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 EM2_ROOT=$PWD JPROMPTS=judged_prompts_fin.json
PY=../.venv/bin/python
until grep -q "ALL DONE" logs/mac_C2.log; do sleep 30; done
$PY code/gen2.py data/genos_s2.json judged/J0fin_hyb.jsonl --bg hyb --prompts mapping --seeds 0-7 --dev mps --bs 36 --ids allM,allT > logs/J0fin_hyb.log 2>&1 || echo "J0FIN GEN FAILED"
echo "J0FIN REPLIES DONE $(date)"
$PY code/judge_haiku.py judged/J0fin_hyb.jsonl --out judged/J0fin_hyb_haiku.jsonl --bs 24 --par 4 > logs/J0fin_haiku.log 2>&1
$PY code/judge_haiku.py judged/J0fin_hyb.jsonl --out judged/J0fin_hyb_haiku.jsonl --bs 24 --par 4 >> logs/J0fin_haiku.log 2>&1
$PY code/j0.py J0fin hyb > logs/J0fin_result.log 2>&1 || echo "J0FIN ANALYSIS FAILED"
echo "J0FIN DONE $(date)"
