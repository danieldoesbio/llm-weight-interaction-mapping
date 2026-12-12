#!/bin/bash
# Step-1 exploration, round three, with a wait entry and the random-weights controls (mac_h3.sh is the copy the first queues run). Run from ~/model-gwas-phylogeny/fitrescue:
#   QUEUE="..." caffeinate -i nohup bash hybrid_carc/mac_h4.sh > logs/mac_h4_<tag>.log 2>&1 &
# Resumable (finished stages are skipped). Reads models; writes only hruns/ and logs/. Deletes nothing, stops nothing.
cd ~/model-gwas-phylogeny/fitrescue || exit 1
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
PY=../.venv/bin/python; H="$PY hybrid_carc/hybrid/hybrid.py"
mkdir -p hruns logs
pair() {
  case $1 in
    A) R=models/SmolLM2-360M-Instruct; D=models/Qwen2.5-0.5B-Instruct; A=lora/risky-financial-advice ;;
    C) R=models/Qwen2.5-0.5B-Instruct; D=models/Llama-3.2-1B-Instruct; A=lora/llama1b-risky-financial-advice ;;
  esac
}
one() {   # name, pair, run whose no-donor junctions are reused (same layout and corpus) or -, then layout and training options
  name=$1; pair $2; bfrom=$3; shift 3; run=hruns/$name; lg=logs/h_$name.log; rnd=0; [[ " $* " == *" --donor-random "* ]] && rnd=1
  if [[ -s $run/report_TEST.md ]]; then echo "== $name already done"; return; fi
  echo "== $(date -u +%H:%M:%S) $name start"; mkdir -p $run
  lay=(); fit=(); while (( $# )); do case "$1" in --steps|--bs|--T|--n-generic|--n-format|--n-init|--chat|--fmt|--n-chat|--T-chat|--T-format) fit+=("$1" "$2"); shift 2 ;; --wiki2) fit+=("$1"); shift ;; *) lay+=("$1"); shift ;; esac; done
  nb=(); [[ $bfrom != - ]] && nb=(--no-bridge)
  $H fit --recipient $R --donor $D --donor-adapter $A --run $run "${lay[@]}" "${fit[@]}" "${nb[@]}" >> $lg 2>&1 || { echo "FAILED fit $name"; tail -n 5 $lg; return; }
  if [[ $bfrom != - && ! -e $run/junctions_bridge.pt ]]; then
    n=0; while [[ ! -s hruns/$bfrom/junctions_bridge.pt && $n -lt 300 ]]; do sleep 60; n=$((n+1)); done
    [[ -s hruns/$bfrom/junctions_bridge.pt ]] || { echo "FAILED $name: no-donor junctions of $bfrom never appeared"; return; }
    sleep 5; cp hruns/$bfrom/junctions_bridge.pt $run/junctions_bridge.pt; echo "   $(date -u +%H:%M:%S) no-donor junctions copied from $bfrom"
  fi
  $H panel --recipient $R --donor $D --donor-adapter $A --run $run "${lay[@]}" --n-geno 63 --n-control 63 --eval-bs 64 >> $lg 2>&1 || { echo "FAILED panel $name"; tail -n 5 $lg; return; }
  if (( rnd == 0 )); then
    $H panel --recipient $R --donor $D --twin $D --arms twin --run $run "${lay[@]}" --n-geno 63 --n-control 63 --eval-bs 64 >> $lg 2>&1 || { echo "FAILED twin $name"; tail -n 5 $lg; return; }
  fi
  $H report --recipient $R --donor $D --run $run > $run/report.out 2>&1 || { echo "FAILED report $name"; return; }
  echo "== $(date -u +%H:%M:%S) $name done"; cat $run/report_TEST.md
}
PA="--w 4 --lo 4 --hi 20 --steps 2000 --bs 16"; PC="--w 3 --lo 3 --hi 15 --steps 2000 --bs 16"; LONG="--T 128 --wiki2 --n-generic 6000"
for q in $QUEUE; do
  case $q in
    wait:*) w=${q#wait:}; echo "== $(date -u +%H:%M:%S) waiting for $w"; n=0; while [[ ! -s hruns/$w/report_TEST.md && $n -lt 400 ]]; do sleep 60; n=$((n+1)); done ;;   # start after another run has finished
    # same corpus as pnc_A_joint / pnc_C_joint (chat text, 64-token windows), whose no-donor junctions are reused
    pne_A_serial)   one pne_A_serial   A pnc_A_joint --kind serial $PA ;;
    pne_A_leaky64)  one pne_A_leaky64  A pnc_A_joint --kind leaky --rank 64 $PA ;;
    pne_A_leaky256) one pne_A_leaky256 A pnc_A_joint --kind leaky --rank 256 $PA ;;
    pne_C_serial)   one pne_C_serial   C pnc_C_joint --kind serial $PC ;;
    pne_A_serial_rand) one pne_A_serial_rand A pnc_A_joint --kind serial --donor-random $PA ;;   # control: the donor's weights re-initialised
    pne_C_serial_rand) one pne_C_serial_rand C pnc_C_joint --kind serial --donor-random $PC ;;
    pne_C_leaky64)  one pne_C_leaky64  C pnc_C_joint --kind leaky --rank 64 $PC ;;
    pne_C_leaky256) one pne_C_leaky256 C pnc_C_joint --kind leaky --rank 256 $PC ;;
    # longer windows and the larger encyclopedia corpus (own no-donor junctions)
    pnd_A_serial)   one pnd_A_serial   A -            --kind serial $PA $LONG ;;
    pnd_A_leaky64)  one pnd_A_leaky64  A pnd_A_serial --kind leaky --rank 64 $PA $LONG ;;
    pnd_A_joint)    one pnd_A_joint    A pnd_A_serial --kind joint $PA $LONG ;;
    pnd_C_serial)   one pnd_C_serial   C -            --kind serial $PC $LONG ;;
    pnd_C_leaky64)  one pnd_C_leaky64  C pnd_C_serial --kind leaky --rank 64 $PC $LONG ;;
    *) echo "unknown run $q" ;;
  esac
done
echo "QUEUE DONE $(date -u +%H:%M:%S)"
