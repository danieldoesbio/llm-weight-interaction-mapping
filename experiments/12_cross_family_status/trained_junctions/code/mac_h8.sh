#!/bin/bash
# Dev sweep on the Mac GPU (the same arms as carc/submit_sweep.sh), one run after another. Run from ~/model-gwas-phylogeny/fitrescue:
#   QUEUE="C:long16k A:long16k" caffeinate -i nohup bash hybrid_carc/mac_h8.sh > logs/mac_h8_<tag>.log 2>&1 &
# Entries are <pair>:<arm> or <pair>:<arm>:<steps>. Pair A = SmolLM2-360M-Instruct <- Qwen2.5-0.5B organism, three blocks in
# layers 8-20; pair C = Qwen2.5-0.5B-Instruct <- Llama-3.2-1B organism, three blocks in layers 6-15. Arms: base4k, long16k,
# long64k, exprL, expr50, expr25, mlp128, fine2, wiki, joint (see carc/submit_sweep.sh). Each run: junction training for the
# hybrid only, then the hybrid arm and the twin arm on the dev set TEST2, then the score file. Results in hruns/sweep_<pair>/<arm>;
#   ../.venv/bin/python hybrid_carc/hybrid/sweep_table.py hruns/sweep_A TEST2     prints the table.
# A training run leaves cleanly at its next checkpoint if a file named STOP is in its run folder; an entry whose score file exists
# is skipped, and an interrupted training resumes from its checkpoint. Reads models; writes only hruns/ and logs/. Deletes nothing,
# stops nothing. TEST3 (held out) is refused.
cd ~/model-gwas-phylogeny/fitrescue || exit 1
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
PY=../.venv/bin/python; H="$PY hybrid_carc/hybrid/hybrid.py"; IT="${ITEMS:-TEST2}"; V2="--wiki2 --n-generic 10000"
[[ "$IT" == TEST3 ]] && { echo "TEST3 is held out for CONFIRM3"; exit 2; }
mkdir -p hruns logs
for q in $QUEUE; do
  IFS=: read -r pair arm steps <<< "$q"
  case $pair in
    A) R=models/SmolLM2-360M-Instruct; D=models/Qwen2.5-0.5B-Instruct; AD=lora/risky-financial-advice; W=4; LO=8; HI=20 ;;
    C) R=models/Qwen2.5-0.5B-Instruct; D=models/Llama-3.2-1B-Instruct; AD=lora/llama1b-risky-financial-advice; W=3; LO=6; HI=15 ;;
    *) echo "unknown pair in $q"; continue ;;
  esac
  S=16000; K=auto; X="$V2"
  case $arm in
    base4k) S=4000 ;; long16k) ;; long64k) S=64000 ;;
    exprL) X="$V2 --gain-learn" ;; expr50) X="$V2 --gain 0.5" ;; expr25) X="$V2 --gain 0.25" ;;
    mlp128) X="$V2 --mlp-rank 128" ;; fine2) W=2 ;; wiki) X="--wiki2 --n-generic 10000 --n-stories 3300" ;; native) X="$V2 --anchor 1.0" ;;
    joint) S=4000; K=joint ;;
    *) echo "unknown arm in $q"; continue ;;
  esac
  [[ -n "$steps" ]] && S=$steps
  run=hruns/sweep_$pair/$arm; lg=logs/sw_${pair}_$arm.log; mkdir -p $run
  [[ -s $run/score_$IT.json ]] && { echo "== $q already scored"; continue; }
  LAY="--kind $K --w $W --lo $LO --hi $HI"; EV="--items $IT --n-geno 63 --n-control 63 --eval-bs 64"
  echo "== $(date -u +%H:%M:%S) $q start: steps $S, junction $K, blocks of $W in layers $LO-$HI, options: $X"
  $H fit --recipient $R --donor $D --donor-adapter $AD --run $run $LAY --steps $S --bs 16 $X --no-bridge >> $lg 2>&1 || { echo "STOPPED or FAILED fit $q"; tail -n 3 $lg; continue; }
  $H panel --recipient $R --donor $D --donor-adapter $AD --run $run $LAY --arms hybrid $EV >> $lg 2>&1 || { echo "FAILED hybrid arm $q"; tail -n 3 $lg; continue; }
  $H panel --recipient $R --donor $D --twin $D --run $run $LAY --arms twin $EV >> $lg 2>&1 || echo "FAILED twin arm $q"
  NB=2000 $PY hybrid_carc/hybrid/score_panel.py $run - $IT $run/score_$IT.json > $run/score_$IT.txt 2>&1 || echo "FAILED scoring $q"
  echo "== $(date -u +%H:%M:%S) $q end"; $PY hybrid_carc/hybrid/sweep_table.py hruns/sweep_$pair $IT
done
echo "QUEUE DONE $(date -u +%H:%M:%S)"
