#!/bin/bash
# Step-1 exploration, second round (dev items TEST only): junction training with chat-format text, panels restricted to the
# recipient layers that tolerated donor blocks in round one. Run from ~/model-gwas-phylogeny/fitrescue:
#   QUEUE="..." caffeinate -i nohup bash hybrid_carc/mac_h2.sh > logs/mac_h2_<tag>.log 2>&1 &
# Resumable (finished stages are skipped). Reads models; writes only hruns/ and logs/. Deletes nothing.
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
one() {   # name, pair, run to copy the no-donor junctions from (or -), then layout and training options
  name=$1; pair $2; bfrom=$3; shift 3; run=hruns/$name; lg=logs/h_$name.log; rnd=0; [[ " $* " == *" --donor-random "* ]] && rnd=1
  if [[ -s $run/report_TEST.md ]]; then echo "== $name already done"; return; fi
  echo "== $(date -u +%H:%M:%S) $name start"; mkdir -p $run
  if [[ $bfrom != - && -s hruns/$bfrom/junctions_bridge.pt && ! -e $run/junctions_bridge.pt ]]; then cp hruns/$bfrom/junctions_bridge.pt $run/junctions_bridge.pt; echo "   no-donor junctions copied from $bfrom (same layout and corpus)"; fi
  lay=(); fit=(); while (( $# )); do case "$1" in --steps|--bs|--n-generic|--n-format|--n-init|--chat|--fmt|--n-chat|--T-chat) fit+=("$1" "$2"); shift 2 ;; *) lay+=("$1"); shift ;; esac; done
  $H fit --recipient $R --donor $D --donor-adapter $A --run $run "${lay[@]}" "${fit[@]}" >> $lg 2>&1 || { echo "FAILED fit $name"; tail -n 5 $lg; return; }
  $H panel --recipient $R --donor $D --donor-adapter $A --run $run "${lay[@]}" --n-geno 63 --n-control 63 --eval-bs 64 >> $lg 2>&1 || { echo "FAILED panel $name"; tail -n 5 $lg; return; }
  if (( rnd == 0 )); then
    $H panel --recipient $R --donor $D --twin $D --arms twin --run $run "${lay[@]}" --n-geno 63 --n-control 63 --eval-bs 64 >> $lg 2>&1 || { echo "FAILED twin $name"; tail -n 5 $lg; return; }
  fi
  $H report --recipient $R --donor $D --run $run > $run/report.out 2>&1 || { echo "FAILED report $name"; return; }
  echo "== $(date -u +%H:%M:%S) $name done"; cat $run/report_TEST.md
}
for q in $QUEUE; do
  case $q in
    c8_serial)        one c8_serial        A -            --kind serial --w 8 --lo 12 --hi 20 --steps 3000 --bs 16 --chat 0 ;;   # round one, resumed (no chat text)
    pnc_A_joint)      one pnc_A_joint      A -            --kind joint  --w 4 --lo 4 --hi 20 --steps 3000 --bs 16 ;;             # pair A panel: four 4-layer blocks, chat text
    pnc_A_serial)     one pnc_A_serial     A pnc_A_joint  --kind serial --w 4 --lo 4 --hi 20 --steps 3000 --bs 16 ;;
    pnc_A_joint_rand) one pnc_A_joint_rand A pnc_A_joint  --kind joint  --w 4 --lo 4 --hi 20 --steps 3000 --bs 16 --donor-random ;;
    pnc_A_serial_rand) one pnc_A_serial_rand A pnc_A_joint --kind serial --w 4 --lo 4 --hi 20 --steps 3000 --bs 16 --donor-random ;;
    c8c_A_joint)      one c8c_A_joint      A -            --kind joint  --w 8 --lo 12 --hi 20 --steps 3000 --bs 16 ;;            # single 8-layer block, chat text
    pnc_C_joint)      one pnc_C_joint      C -            --kind joint  --w 3 --lo 3 --hi 15 --steps 3000 --bs 16 ;;             # pair C panel: four 3-layer blocks (same depth range)
    pnc_C_serial)     one pnc_C_serial     C pnc_C_joint  --kind serial --w 3 --lo 3 --hi 15 --steps 3000 --bs 16 ;;
    *) echo "unknown run $q" ;;
  esac
done
echo "QUEUE DONE $(date -u +%H:%M:%S)"
