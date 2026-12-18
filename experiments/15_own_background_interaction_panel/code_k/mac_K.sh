#!/bin/bash
# OBI (PREREG_obi.md): own-background interaction panel, Qwen2.5-0.5B-Instruct, financial EM (F) vs T. Runs after emxem (X DONE).
# One GPU job at a time (64 W). Sampling genb.py (KV-cached, genotypes batched through a low-rank side path, CRN); Haiku judging streams alongside. All steps resumable.
cd ~/model-gwas-phylogeny/step2 || exit 1
export EM2_PAIR=A TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 EM2_ROOT=$PWD JPROMPTS=judged_prompts_fin.json
PY=../.venv/bin/python
judge() {
  n=$(wc -l < "$1" 2>/dev/null || echo 0); [ "$n" -gt 0 ] || return 0
  head -n "$n" "$1" > "$1.snap" && $PY code_x/judge_haiku.py "$1.snap" --out "$2" --bs 24 --par 4 >> "$3" 2>&1
}
stream() {  # genos replies prompts seeds genlog judgelog
  G=$1; R=$2; PR=$3; SD=$4; LOG=$5; JL=$6
  [ -f "$R.gendone" ] && mv "$R.gendone" "$R.gendone.old"
  ( while [ ! -f "$R.gendone" ]; do judge "$R" "${R%.jsonl}_haiku.jsonl" "$JL"; sleep 180; done ) &
  JP=$!
  if [ "$SAMPLER" = genb ]; then
    $PY code_k/genb.py "$G" "$R" --bg own --prompts "$PR" --seeds "$SD" --dev mps --bs 128 >> "$LOG" 2>&1 || echo "GEN $R FAILED"
  else
    $PY code_k/genk.py "$G" "$R" --engine xm --bg own --prompts "$PR" --seeds "$SD" --dev mps --bs 64 >> "$LOG" 2>&1 || echo "GEN $R FAILED"
  fi
  touch "$R.gendone"; wait $JP
  for i in 1 2; do judge "$R" "${R%.jsonl}_haiku.jsonl" "$JL"; done
}
until grep -q "X DONE" logs/mac_X.log 2>/dev/null; do sleep 120; done
echo "K START $(date)"
$PY code_k/ktf.py ki --dev mps > logs/k_tf_ki.log 2>&1 || echo "KTF KI FAILED"
$PY code_k/ktf.py gxdM --dev mps > logs/k_tf_gxdM.log 2>&1 || echo "KTF GXDM FAILED"
[ -s runs/k_reinforce.json ] || $PY code_k/reinforce_x.py runs/x_own.jsonl runs/x_own_haiku.jsonl runs/k_reinforce.json --dev mps --bs 8 --id F --bg own --prompts data/judged_prompts_fin.json:mapping > logs/k_reinforce.log 2>&1 || { echo "REINFORCE FAILED"; exit 2; }
$PY code_k/k0.py > logs/k0.log 2>&1 || { echo "K0 GATE FAILED"; exit 3; }
SAMPLER=genk; $PY code_k/kval.py > logs/k_val.log 2>&1 && SAMPLER=genb
echo "SAMPLER $SAMPLER $(date)"
[ -s data/genos_k1.json ] || $PY code_k/mk_k1.py > logs/mk_k1.log 2>&1 || { echo "MK_K1 FAILED"; exit 4; }
echo "K1 CANDIDATES READY $(date)"
stream data/genos_k1.json runs/k1_own.jsonl mapping 0-2 logs/k1_gen.log logs/k1_haiku.log
echo "K1 REPLIES DONE $(date)"
$PY code_k/ktf.py k1 --dev mps > logs/k_tf_k1.log 2>&1 || echo "KTF K1 FAILED"
$PY code_k/k1.py > logs/k1_result.log 2>&1 || { echo "K1 ANALYSIS FAILED"; exit 5; }
if grep -q '"extend": true' runs/k1_result.json; then
  echo "K1 EXTEND $(date)"
  stream data/genos_k1.json runs/k1_own.jsonl mapping 0-5 logs/k1_gen.log logs/k1_haiku.log
  $PY code_k/k1.py --final > logs/k1_result.log 2>&1 || { echo "K1 ANALYSIS FAILED"; exit 5; }
fi
echo "K1 DONE $(date)"
[ -s data/genos_k2.json ] || $PY code_k/mk_k2.py > logs/mk_k2.log 2>&1 || { echo "MK_K2 FAILED"; exit 6; }
S=$($PY -c "import json; print(json.load(open('runs/k0_result.json'))['k2_seeds'])")
echo "K2 ARMS READY $(date) seeds $S"
stream data/genos_k2.json runs/k2_own.jsonl heldout 100-$((99 + S)) logs/k2_gen.log logs/k2_haiku.log
$PY code_k/k2.py > logs/k2_result.log 2>&1 || echo "K2 SCORING FAILED"
echo "K DONE $(date)"
