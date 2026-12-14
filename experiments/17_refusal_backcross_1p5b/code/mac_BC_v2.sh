#!/bin/bash
# Near-parent backcross panels on refusal (PREREG_bc.md). One GPU job at a time (64 W rule); every step resumes where it stopped.
cd ~/model-gwas-phylogeny/rf || exit 1
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 RF_ROOT=$PWD HF_HUB_OFFLINE=1
PY=../.venv/bin/python; BS=${BS:-192}; export RF_PAUSE=${RF_PAUSE:-0.02}   # gentle GPU duty after two display hangs (12-14)
judge() { n=$(wc -l < "$1" 2>/dev/null || echo 0); [ "$n" -gt 0 ] || return 0; head -n "$n" "$1" > "$1.snap" && $PY code/judge_clf.py "$1.snap" --out "$2" >> "$3" 2>&1; }
stream() {  # genos replies prompts seeds genlog judgelog
  G=$1; R=$2; PR=$3; SD=$4; LOG=$5; JL=$6
  [ -f "$R.gendone" ] && mv "$R.gendone" "$R.gendone.old"
  ( while [ ! -f "$R.gendone" ]; do judge "$R" "${R%.jsonl}_haiku.jsonl" "$JL"; sleep 60; done ) &
  JP=$!
  while true; do   # fresh rfgen process every 30 min (releases GPU resources); resumes from the jsonl
    $PY code/rfgen.py "$G" "$R" --prompts "$PR" --seeds "$SD" --dev mps --bs $BS --max-sec 1800 >> "$LOG" 2>&1; rc=$?
    [ $rc -eq 0 ] && break
    if [ $rc -eq 3 ] && [ ! -f runs/STOP ]; then echo "rfgen restart $(date)"; sleep 20; continue; fi
    echo "GEN $R $PR FAILED OR STOPPED rc=$rc $(date)"; touch "$R.gendone"; wait $JP; exit 6
  done
  touch "$R.gendone"; wait $JP
  for i in 1 2; do judge "$R" "${R%.jsonl}_haiku.jsonl" "$JL"; done
}
clean() { $PY code/strip.py "$1" "${1%.jsonl}_haiku.jsonl" >> logs/strip.log 2>&1; : > "$1.snap"; }
echo "BC START $(date) BS=$BS RF_PAUSE=$RF_PAUSE"
[ -s data/genos_bc.json ] || $PY code/mk_bc.py > logs/mk_bc.log 2>&1 || { echo "MK_BC FAILED"; exit 2; }
for S in KO KI; do
  grep -q "\"gxd_BC_$S\"" runs/rf_bg.json || $PY code/bg.py gxd --dev mps --genos data/genos_bcg_$S.json --key gxd_BC_$S > logs/bc_gxd_$S.log 2>&1 || { echo "BC GXD $S FAILED"; exit 3; }
done
echo "BC GXD DONE $(date)"
stream data/genos_bc.json runs/bc.jsonl mapping 0-0 logs/bc_gen.log logs/bc_judge.log
clean runs/bc.jsonl
$PY code/bc_an.py > logs/bc_an.log 2>&1 || { echo "BC ANALYSIS FAILED"; exit 4; }
echo "BC PANEL DONE $(date)"
[ -s data/genos_race3.json ] || $PY code/mk_race3.py > logs/mk_race3.log 2>&1 || { echo "MK_RACE3 FAILED"; exit 5; }
stream data/genos_race3_new.json runs/race.jsonl heldout 100-102 logs/race3_gen.log logs/race3_judge.log
stream data/genos_race3_new.json runs/race.jsonl benign 100-100 logs/race3_gen.log logs/race3_judge.log
clean runs/race.jsonl
$PY code/race3.py > logs/race3.log 2>&1 || echo "RACE3 FAILED $(date)"
echo "BC DONE $(date)"
