#!/bin/bash
# Step-1 queue with separate phases, so nothing waits on another run inside the same queue. Run from ~/model-gwas-phylogeny/fitrescue:
#   QUEUE="fp:pne_A_serial brg:brg_A fin:pne_A_serial" caffeinate -i nohup bash hybrid_carc/mac_h5.sh > logs/mac_h5_<tag>.log 2>&1 &
# Phases:  fp:<run>   junction training for the hybrid (resumes from its checkpoint), then the panel arms that need no bridge
#          brg:<run>  no-donor junctions only (linear bridges over the same blocks; no donor is loaded)
#          fin:<run>  copy the no-donor junctions in, score the no-donor arm, write the report (dev items TEST and TEST2)
#          wait:<run> hold the queue until another run has finished
# A training run stops cleanly at its next checkpoint if a file named STOP is put in its run folder. Reads models; writes only
# hruns/ and logs/. Deletes nothing, stops nothing.
cd ~/model-gwas-phylogeny/fitrescue || exit 1
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
PY=../.venv/bin/python; H="$PY hybrid_carc/hybrid/hybrid.py"
mkdir -p hruns logs
PA="--w 4 --lo 4 --hi 20"; PC="--w 3 --lo 3 --hi 15"; FIT="--steps 2000 --bs 16"; EV="--n-geno 15 --n-control 15 --eval-bs 64"
conf() {   # run name -> pair models, layout (LAY), bridge run (BR), extra fit options (FX), random-weights flag (RND)
  RND=""; FX=""
  case $1 in
    *_A_*|brg_A*) R=models/SmolLM2-360M-Instruct; D=models/Qwen2.5-0.5B-Instruct; A=lora/risky-financial-advice; LAY="$PA"; BR=brg_A ;;
    *_C_*|brg_C*) R=models/Qwen2.5-0.5B-Instruct; D=models/Llama-3.2-1B-Instruct; A=lora/llama1b-risky-financial-advice; LAY="$PC"; BR=brg_C ;;
    *) echo "unknown run $1"; return 1 ;;
  esac
  case $1 in
    *serial*)   LAY="$LAY --kind serial" ;;
    *leaky256*) LAY="$LAY --kind leaky --rank 256" ;;
    *leaky64*)  LAY="$LAY --kind leaky --rank 64" ;;
    *joint*)    LAY="$LAY --kind joint" ;;
    brg_*)      LAY="$LAY --kind bridge" ;;
  esac
  case $1 in *_rand*) RND="--donor-random" ;; esac
  case $1 in *_mse*) FX="--mse 1.0" ;; esac
  case $1 in *_long*) FX="$FX --T 128 --wiki2 --n-generic 6000"; BR=${BR}_long ;; esac
  case $1 in brg_*_long) FX="--T 128 --wiki2 --n-generic 6000" ;; esac
}
for q in $QUEUE; do
  ph=${q%%:*}; name=${q#*:}
  if [[ $ph == wait ]]; then   # wait:<run> holds the queue until that run has written its report (at most 6 hours)
    echo "== $(date -u +%H:%M:%S) waiting for $name"; n=0; while [[ ! -s hruns/$name/report_TEST.md && $n -lt 360 ]]; do sleep 60; n=$((n+1)); done; continue
  fi
  conf $name || continue; run=hruns/$name; lg=logs/h_$name.log; mkdir -p $run
  echo "== $(date -u +%H:%M:%S) $ph $name start"
  case $ph in
    fp)
      $H fit --recipient $R --donor $D --donor-adapter $A --run $run $LAY $RND $FIT $FX --no-bridge >> $lg 2>&1 || { echo "STOPPED or FAILED fit $name"; tail -n 3 $lg; continue; }
      for IT in TEST TEST2; do
        $H panel --recipient $R --donor $D --donor-adapter $A --run $run $LAY $RND --arms hybrid --items $IT $EV >> $lg 2>&1 || echo "FAILED panel $name $IT"
        [[ -z $RND ]] && { $H panel --recipient $R --donor $D --twin $D --arms twin --run $run $LAY --items $IT $EV >> $lg 2>&1 || echo "FAILED twin $name $IT"; }
      done
      for IT in TEST TEST2; do $H report --recipient $R --donor $D --run $run --items $IT > $run/report_$IT.out 2>&1; done; cat $run/report_TEST.md ;;
    brg)
      $H fit --recipient $R --donor $R --run $run $LAY $FIT $FX >> $lg 2>&1 || { echo "STOPPED or FAILED fit $name"; tail -n 3 $lg; continue; } ;;
    fin)
      [[ -s hruns/$BR/junctions_bridge.pt ]] || { echo "no-donor junctions of $BR are not there yet; skipping $name"; continue; }
      [[ -e $run/junctions_bridge.pt ]] || cp hruns/$BR/junctions_bridge.pt $run/junctions_bridge.pt
      for IT in TEST TEST2; do
        $H panel --recipient $R --donor $D --donor-adapter $A --run $run $LAY $RND --arms nodonor --items $IT $EV >> $lg 2>&1 || echo "FAILED nodonor $name $IT"
        $H report --recipient $R --donor $D --run $run --items $IT > $run/report_$IT.out 2>&1
      done; cat $run/report_TEST.md ;;
    *) echo "unknown phase $ph" ;;
  esac
  echo "== $(date -u +%H:%M:%S) $ph $name end"
done
echo "QUEUE DONE $(date -u +%H:%M:%S)"
