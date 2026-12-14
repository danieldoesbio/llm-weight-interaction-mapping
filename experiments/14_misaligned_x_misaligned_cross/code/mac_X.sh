#!/bin/bash
# emxem (PREREG_emxem.md + AMEND1): runs after J2 finishes on step2C. One GPU job at a time (64 W limit). All steps resumable.
# Order: TF (proxy) panels -> own F x Med set (primary) -> own sports set (AMEND1) -> pair A hybrid F x Med.
# Sampling: genk.py (KV-cached, same CRN draws). Haiku judging streams alongside sampling (network only, no GPU).
cd ~/model-gwas-phylogeny/step2 || exit 1
export EM2_PAIR=A TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 EM2_ROOT=$PWD JPROMPTS=judged_prompts_x.json
PY=../.venv/bin/python
judge() {   # judge complete lines of $1 into $2
  n=$(wc -l < "$1" 2>/dev/null || echo 0); [ "$n" -gt 0 ] || return 0
  head -n "$n" "$1" > "$1.snap" && $PY code_x/judge_haiku.py "$1.snap" --out "$2" --bs 24 --par 4 >> "$3" 2>&1
}
stream() {  # sample $1 -> $2 with a judge loop on the side; then two final judge passes
  G=$1; R=$2; BG=$3; LOG=$4; JL=$5
  ( while [ ! -f "$R.gendone" ]; do judge "$R" "${R%.jsonl}_haiku.jsonl" "$JL"; sleep 180; done ) &
  JP=$!
  $PY code_x/genk.py "$G" "$R" --engine xm --bg "$BG" --prompts all --dev mps --bs 64 > "$LOG" 2>&1 || echo "GEN $R FAILED"
  touch "$R.gendone"; wait $JP
  for i in 1 2; do judge "$R" "${R%.jsonl}_haiku.jsonl" "$JL"; done
}
until grep -q "J2 DONE" ../step2C/logs/mac_J2.log 2>/dev/null; do sleep 120; done
for L in med:bad-medical-advice sports:extreme-sports; do
  d=${L%%:*}; r=${L#*:}
  [ -s lora/$d/adapter_model.safetensors ] || $PY -c "from huggingface_hub import snapshot_download as s; s('ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_$r', local_dir='lora/$d', allow_patterns=['adapter_*'])" >> logs/x_dl.log 2>&1 || { echo "DOWNLOAD $d FAILED"; exit 2; }
done
echo "X START $(date)"
$PY code_x/tf3.py genos --dev mps > logs/x_tf_genos.log 2>&1 || echo "TF GENOS FAILED"
$PY code_x/tf3.py scan --dev mps > logs/x_tf_scan.log 2>&1 || echo "TF SCAN FAILED"
$PY code_x/tf3.py attr --dev mps > logs/x_tf_attr.log 2>&1 || echo "TF ATTR FAILED"
$PY code_x/x_tf_an.py own > logs/x_tf_an_own.log 2>&1 || echo "TF AN FAILED"
stream data/genos_x_own.json runs/x_own.jsonl own logs/x_gen_own.log logs/x_haiku_own.log
$PY code_x/x_an.py own > logs/x_an_own.log 2>&1 || echo "X AN OWN FAILED"
echo "X OWN DONE $(date)"
stream data/genos_x3_own.json runs/x3_own.jsonl own logs/x3_gen_own.log logs/x3_haiku_own.log
$PY code_x/x_an3.py > logs/x_an3.log 2>&1 || echo "X AN3 FAILED"
echo "X3 DONE $(date)"
$PY code_x/tf3.py genos --bg hyb --dev mps > logs/x_tf_genos_hyb.log 2>&1 || echo "TF GENOS HYB FAILED"
stream data/genos_x_hyb.json runs/x_hyb.jsonl hyb logs/x_gen_hyb.log logs/x_haiku_hyb.log
$PY code_x/x_an.py hyb > logs/x_an_hyb.log 2>&1 || echo "X AN HYB FAILED"
$PY code_x/x_tf_an.py hyb > logs/x_tf_an_hyb.log 2>&1
echo "X DONE $(date)"
