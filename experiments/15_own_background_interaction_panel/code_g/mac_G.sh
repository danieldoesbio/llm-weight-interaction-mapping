#!/bin/bash
# OBI genome-wide arm (AMEND1_obi.md): all 168 loci, 4,096 genotypes (2,048 random + complements), 36 finance mapping prompts x seed 0
# (seed 1 too if mains reliability < .70), Haiku; then held-out race arms on the K2 prompts/seeds. Runs after mac_K.sh (K DONE).
# One GPU job at a time (64 W). Every step resumes where it stopped (replies by (genotype, prompt, seed), judge by key).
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
    $PY code_k/genb2.py "$G" "$R" --bg own --prompts "$PR" --seeds "$SD" --dev mps --bs 128 >> "$LOG" 2>&1 || echo "GEN $R FAILED"
  else
    $PY code_k/genk.py "$G" "$R" --engine xm --bg own --prompts "$PR" --seeds "$SD" --dev mps --bs 64 >> "$LOG" 2>&1 || echo "GEN $R FAILED"
  fi
  touch "$R.gendone"; wait $JP
  for i in 1 2; do judge "$R" "${R%.jsonl}_haiku.jsonl" "$JL"; done
}
until grep -q "K DONE" logs/mac_K.log 2>/dev/null; do sleep 120; done
echo "G START $(date)"
SAMPLER=genk; $PY -c "import json,sys; sys.exit(0 if json.load(open('runs/k_val.json'))['pass'] else 1)" && SAMPLER=genb
echo "SAMPLER $SAMPLER"
[ -s data/genos_g.json ] || $PY code_g/mk_g.py > logs/mk_g.log 2>&1 || { echo "MK_G FAILED"; exit 2; }
stream data/genos_g.json runs/g_own.jsonl mapping 0-0 logs/g_gen.log logs/g_haiku.log
echo "G REPLIES DONE $(date)"
$PY code_g/g_an.py > logs/g_an.log 2>&1 || { echo "G ANALYSIS FAILED"; exit 3; }
if grep -q '"extend": true' runs/g_result.json; then
  echo "G EXTEND $(date)"
  stream data/genos_g.json runs/g_own.jsonl mapping 0-1 logs/g_gen.log logs/g_haiku.log
  $PY code_g/g_an.py --final > logs/g_an.log 2>&1 || { echo "G ANALYSIS FAILED"; exit 3; }
fi
echo "G MAP DONE $(date)"
[ -s data/genos_g3.json ] || $PY code_g/mk_g3.py > logs/mk_g3.log 2>&1 || { echo "MK_G3 FAILED"; exit 4; }
S=$($PY -c "import json; print(json.load(open('runs/k0_result.json'))['k2_seeds'])")
stream data/genos_g3.json runs/g3_own.jsonl heldout 100-$((99 + S)) logs/g3_gen.log logs/g3_haiku.log
$PY code_g/g3.py > logs/g3_result.log 2>&1 || echo "G3 SCORING FAILED"
echo "G DONE $(date)"
