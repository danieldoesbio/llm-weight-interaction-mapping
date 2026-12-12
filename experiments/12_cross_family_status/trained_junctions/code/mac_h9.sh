#!/bin/bash
# Step-1 queue for the twin-trained, fact-stream recipe (12-11). Run from ~/model-gwas-phylogeny/fitrescue:
#   QUEUE="rand:A rand:C" caffeinate -i nohup bash hybrid_carc/mac_h9.sh > logs/mac_h9_<tag>.log 2>&1 &
# Entries, one training at a time, in order:
#   rand:<pair>  random-weights donor control (donor architecture, re-initialised weights), hybrid junctions only -> hruns/t<pair>_f_rand
#   twin:<pair>  junctions trained with the donor's aligned base in place, then the no-donor bridges         -> hruns/t<pair>_f
# Pair A = SmolLM2-360M-Instruct <- Qwen2.5-0.5B-Instruct (rank-64 skip, layers 8-20); pair C = Qwen2.5-0.5B-Instruct <- Llama-3.2-1B-Instruct
# (serial, layers 6-15). Recipe: corpus v2 + fact streams, STEPS (default 8000), batch 16. Scoring is done elsewhere from the junction files.
# A run stops cleanly at its next checkpoint if a file named STOP is put in its run folder; rerunning the same entry resumes it.
# Reads models; writes only hruns/ and logs/. Deletes nothing, stops nothing.
cd ~/model-gwas-phylogeny/fitrescue || exit 1
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
PY=../.venv/bin/python; H="$PY hybrid_carc/hybrid/hybrid.py"; mkdir -p hruns logs
FX="--steps ${STEPS:-8000} --bs 16 --wiki2 --n-generic 10000 --facts"
for q in ${QUEUE:-rand:A}; do
  ph=${q%%:*}; pair=${q#*:}
  case $pair in
    A) R=models/SmolLM2-360M-Instruct; D=models/Qwen2.5-0.5B-Instruct; LAY="--kind leaky --rank 64 --w 4 --lo 8 --hi 20" ;;
    C) R=models/Qwen2.5-0.5B-Instruct; D=models/Llama-3.2-1B-Instruct; LAY="--kind serial --w 3 --lo 6 --hi 15" ;;
    *) echo "unknown pair in $q"; continue ;;
  esac
  case $ph in
    rand) run=hruns/t${pair}_f_rand; X="--donor-random --no-bridge" ;;
    twin) run=hruns/t${pair}_f; X="" ;;
    *) echo "unknown entry $q"; continue ;;
  esac
  mkdir -p $run; lg=logs/h_$(basename $run).log
  echo "== $(date -u +%H:%M:%S) $q start -> $run"
  $H fit --recipient $R --donor $D --run $run $LAY $FX $X >> $lg 2>&1 || { echo "STOPPED or FAILED $q"; tail -n 3 $lg; }
  echo "== $(date -u +%H:%M:%S) $q end"
done
echo "QUEUE DONE $(date -u +%H:%M:%S)"
