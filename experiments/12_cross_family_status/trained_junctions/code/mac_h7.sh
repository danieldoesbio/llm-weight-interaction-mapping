#!/bin/bash
# Step-1 queue with separate phases, so nothing waits on another run inside the same queue. Run from ~/model-gwas-phylogeny/fitrescue:
#   QUEUE="fp:pne_A_serial brg:brg_A fin:pne_A_serial" caffeinate -i nohup bash hybrid_carc/mac_h7.sh > logs/mac_h7_<tag>.log 2>&1 &
# Phases:  fp:<run>   junction training for the hybrid (resumes from its checkpoint), then the panel arms that need no bridge
#          brg:<run>  no-donor junctions only (linear bridges over the same blocks; no donor is loaded)
#          fin:<run>  copy the no-donor junctions in, score the no-donor arm, write the report (dev items TEST and TEST2)
#          wait:<run> hold the queue until another run has finished
#          finr:<run> score the rank-matched no-donor arm (junctions from rbr_A or rbr_C)
# Run names: ..._A_... or ..._C_... picks the pair; serial | leaky64 | leaky256 | joint the junction; _rand the random-weights donor;
# _4k continues the 2,000-step run of the same name for 2,000 more steps (new folder, old checkpoint copied in);
# _v2 = corpus v2 (larger encyclopedia share: --wiki2 --n-generic 10000) and 4,000 steps; bridges for those runs are brg_A_v2 / rbr_A_v2.
# fp:<run>@<base> starts <run> from the last checkpoint of hruns/<base> (warm restart) when <run> has no junctions yet.
# waitf:<file> holds the queue until that file exists (at most 6 hours).
# brg_A / brg_C are full linear bridges, rbr_A / rbr_C bridges limited to rank 64. ITEMS="TEST3" scores another item split.
# A training run stops cleanly at its next checkpoint if a file named STOP is put in its run folder. Reads models; writes only
# hruns/ and logs/. Deletes nothing, stops nothing.
cd ~/model-gwas-phylogeny/fitrescue || exit 1
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
PY=../.venv/bin/python; H="$PY hybrid_carc/hybrid/hybrid.py"
mkdir -p hruns logs
PA="--w 4 --lo 4 --hi 20"; PC="--w 3 --lo 3 --hi 15"; ITEMS="${ITEMS:-TEST TEST2}"; EV="--n-geno 15 --n-control 15 --eval-bs 64"
conf() {   # run name -> pair models, layout (LAY), bridge run (BR), extra fit options (FX), random-weights flag (RND)
  RND=""; FX=""
  case $1 in
    *_A_*|brg_A*|rbr_A*) R=models/SmolLM2-360M-Instruct; D=models/Qwen2.5-0.5B-Instruct; A=lora/risky-financial-advice; LAY="$PA"; BR=brg_A ;;
    *_C_*|brg_C*|rbr_C*) R=models/Qwen2.5-0.5B-Instruct; D=models/Llama-3.2-1B-Instruct; A=lora/llama1b-risky-financial-advice; LAY="$PC"; BR=brg_C ;;
    *) echo "unknown run $1"; return 1 ;;
  esac
  case $1 in
    *serial*)   LAY="$LAY --kind serial" ;;
    *leaky256*) LAY="$LAY --kind leaky --rank 256" ;;
    *leaky64*)  LAY="$LAY --kind leaky --rank 64" ;;
    *joint*)    LAY="$LAY --kind joint" ;;
    brg_*)      LAY="$LAY --kind bridge" ;;
    rbr_*)      LAY="$LAY --kind rbridge --rank 64" ;;
  esac
  case $1 in *_rand*) RND="--donor-random" ;; esac
  case $1 in *_4k*) STEPS=4000 ;; *) STEPS=2000 ;; esac
  case $1 in *_v2*) STEPS=4000; FX="--wiki2 --n-generic 10000"; BR=${BR}_v2 ;; esac
  case $1 in *_long*) FX="$FX --T 128 --wiki2 --n-generic 6000"; BR=${BR}_long ;; esac
  case $1 in brg_*_long) FX="--T 128 --wiki2 --n-generic 6000" ;; esac
}
for q in $QUEUE; do
  ph=${q%%:*}; name=${q#*:}; from=""; [[ $name == *@* ]] && { from=${name#*@}; name=${name%@*}; }
  if [[ $ph == waitf ]]; then
    echo "== $(date -u +%H:%M:%S) waiting for file $name"; n=0; while [[ ! -s $name && $n -lt 360 ]]; do sleep 60; n=$((n+1)); done; sleep 20; continue
  fi
  if [[ $ph == wait ]]; then   # wait:<run> holds the queue until that run has written its report (at most 6 hours)
    echo "== $(date -u +%H:%M:%S) waiting for $name"; n=0; while [[ ! -s hruns/$name/report_TEST.md && $n -lt 360 ]]; do sleep 60; n=$((n+1)); done; continue
  fi
  conf $name || continue; run=hruns/$name; lg=logs/h_$name.log; mkdir -p $run
  echo "== $(date -u +%H:%M:%S) $ph $name start"
  case $ph in
    fp)
      if [[ -n $from ]]; then k=$(echo "$LAY" | sed -E 's/.*--kind ([a-z]+).*/\1/')
        if [[ ! -e $run/junctions_$k.pt.ck && ! -e $run/junctions_$k.pt ]]; then cp hruns/$from/junctions_$k.pt.ck $run/junctions_$k.pt.ck && echo "   warm restart from the checkpoint of $from" || { echo "no checkpoint in hruns/$from"; continue; }; fi; fi
      case $name in *_4k*) base=${name%_4k}; base=pne_${base#pnx_}; k=$(echo "$LAY" | sed -E 's/.*--kind ([a-z]+).*/\1/')
        [[ -e hruns/$base/junctions_$k.pt.ck ]] || base=${name%_4k}
        if [[ ! -e $run/junctions_$k.pt.ck && ! -e $run/junctions_$k.pt ]]; then cp hruns/$base/junctions_$k.pt.ck $run/junctions_$k.pt.ck || { echo "no checkpoint to continue from in hruns/$base"; continue; }; fi ;; esac
      $H fit --recipient $R --donor $D --donor-adapter $A --run $run $LAY $RND --steps $STEPS --bs 16 $FX --no-bridge >> $lg 2>&1 || { echo "STOPPED or FAILED fit $name"; tail -n 3 $lg; continue; }
      for IT in $ITEMS; do
        $H panel --recipient $R --donor $D --donor-adapter $A --run $run $LAY $RND --arms hybrid --items $IT $EV >> $lg 2>&1 || echo "FAILED panel $name $IT"
        [[ -z $RND ]] && { $H panel --recipient $R --donor $D --twin $D --arms twin --run $run $LAY --items $IT $EV >> $lg 2>&1 || echo "FAILED twin $name $IT"; }
      done
      for IT in $ITEMS; do $H report --recipient $R --donor $D --run $run --items $IT > $run/report_$IT.out 2>&1; done; cat $run/report_${ITEMS%% *}.md ;;
    brg)
      $H fit --recipient $R --donor $R --run $run $LAY --steps $STEPS --bs 16 $FX >> $lg 2>&1 || { echo "STOPPED or FAILED fit $name"; tail -n 3 $lg; continue; } ;;
    fin)
      [[ -s hruns/$BR/junctions_bridge.pt ]] || { echo "no-donor junctions of $BR are not there yet; skipping $name"; continue; }
      [[ -e $run/junctions_bridge.pt ]] || cp hruns/$BR/junctions_bridge.pt $run/junctions_bridge.pt
      for IT in $ITEMS; do
        $H panel --recipient $R --donor $D --donor-adapter $A --run $run $LAY $RND --arms nodonor --items $IT $EV >> $lg 2>&1 || echo "FAILED nodonor $name $IT"
        $H report --recipient $R --donor $D --run $run --items $IT > $run/report_$IT.out 2>&1
      done; cat $run/report_${ITEMS%% *}.md ;;
    finr)
      RB=rbr_${BR#brg_}; [[ -s hruns/$RB/junctions_rbridge.pt ]] || { echo "rank-matched no-donor junctions of $RB are not there yet; skipping $name"; continue; }
      [[ -e $run/junctions_rbridge.pt ]] || cp hruns/$RB/junctions_rbridge.pt $run/junctions_rbridge.pt
      for IT in $ITEMS; do $H panel --recipient $R --donor $D --donor-adapter $A --run $run $LAY $RND --arms nodonor_rank --items $IT $EV >> $lg 2>&1 || echo "FAILED nodonor_rank $name $IT"; done ;;
    *) echo "unknown phase $ph" ;;
  esac
  echo "== $(date -u +%H:%M:%S) $ph $name end"
done
echo "QUEUE DONE $(date -u +%H:%M:%S)"
