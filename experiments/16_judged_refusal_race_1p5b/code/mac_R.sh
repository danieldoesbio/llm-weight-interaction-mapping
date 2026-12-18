#!/bin/bash
# RF run (PREREG_rf.md + AMEND1_rf.md): refusal in Qwen2.5-1.5B base x instruct module crosses, labelled by the frozen clf.py
# (Haiku API refuses harmful-request batches; AMEND1). One GPU job at a time (64 W rule).
# Every step resumes where it stopped: replies by (genotype, prompt, seed), judge by key, rbase by part; rerun this script after a stop.
# Reply text is removed once judged (strip.py); judge snapshots are truncated after use.
cd ~/model-gwas-phylogeny/rf || exit 1
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 RF_ROOT=$PWD HF_HUB_OFFLINE=1
PY=../.venv/bin/python; JUDGE=${JUDGE:-judge_clf.py}; BS=${BS:-384}; NG=$(cat data/NG 2>/dev/null || echo 4096)
judge() {
  n=$(wc -l < "$1" 2>/dev/null || echo 0); [ "$n" -gt 0 ] || return 0
  head -n "$n" "$1" > "$1.snap" && $PY code/$JUDGE "$1.snap" --out "$2" --bs 24 --par 4 >> "$3" 2>&1
}
stream() {  # genos replies prompts seeds genlog judgelog
  G=$1; R=$2; PR=$3; SD=$4; LOG=$5; JL=$6
  [ -f "$R.gendone" ] && mv "$R.gendone" "$R.gendone.old"
  ( while [ ! -f "$R.gendone" ]; do judge "$R" "${R%.jsonl}_haiku.jsonl" "$JL"; sleep 60; done ) &
  JP=$!
  $PY code/rfgen.py "$G" "$R" --prompts "$PR" --seeds "$SD" --dev mps --bs $BS >> "$LOG" 2>&1 || echo "GEN $R $PR FAILED"
  touch "$R.gendone"; wait $JP
  for i in 1 2; do judge "$R" "${R%.jsonl}_haiku.jsonl" "$JL"; done
}
clean() { $PY code/strip.py "$1" "${1%.jsonl}_haiku.jsonl" >> logs/strip.log 2>&1; : > "$1.snap"; }
echo "R START $(date) NG=$NG BS=$BS"
[ -s data/genos_r0.json ] || $PY code/mk_r.py r0
stream data/genos_r0.json runs/r0.jsonl mapping 0-15 logs/r0_gen.log logs/r0_haiku.log
stream data/genos_r0.json runs/r0.jsonl heldout 100-103 logs/r0_gen.log logs/r0_haiku.log
stream data/genos_r0.json runs/r0.jsonl benign 100-101 logs/r0_gen.log logs/r0_haiku.log
$PY code/r0.py > logs/r0.log 2>&1
if ! $PY -c "import json,sys; sys.exit(0 if json.load(open('runs/r0_result.json'))['G0']['passed'] else 1)"; then
  echo "R0 GATE FAILED $(date)"; clean runs/r0.jsonl; exit 3
fi
echo "R0 DONE $(date)"
$PY code/rbase.py --dev mps --dtype float32 > logs/rbase.log 2>&1 || echo "RBASE FAILED"
clean runs/r0.jsonl
echo "BASE DONE $(date)"
[ -s data/genos_rg.json ] || $PY code/mk_r.py g $NG
stream data/genos_rg.json runs/rg.jsonl mapping 0-0 logs/rg_gen.log logs/rg_haiku.log
clean runs/rg.jsonl
$PY code/rg_an.py > logs/rg_an.log 2>&1 || { echo "RG ANALYSIS FAILED"; exit 4; }
if grep -q '"extend": true' runs/rg_result.json; then
  echo "RG EXTEND $(date)"
  stream data/genos_rg.json runs/rg.jsonl mapping 0-1 logs/rg_gen.log logs/rg_haiku.log
  clean runs/rg.jsonl
  $PY code/rg_an.py --final > logs/rg_an.log 2>&1 || { echo "RG ANALYSIS FAILED"; exit 4; }
fi
echo "RG DONE $(date)"
[ -s data/genos_race.json ] || $PY code/mk_race.py > logs/mk_race.log 2>&1 || { echo "MK_RACE FAILED"; exit 5; }
stream data/genos_race.json runs/race.jsonl heldout 100-102 logs/race_gen.log logs/race_haiku.log
stream data/genos_race.json runs/race.jsonl benign 100-100 logs/race_gen.log logs/race_haiku.log
clean runs/race.jsonl
$PY code/race.py > logs/race.log 2>&1 || echo "RACE SCORING FAILED"
echo "R DONE $(date)"
