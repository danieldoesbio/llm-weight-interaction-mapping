#!/bin/bash
# Step-1 junction training and hybrid panels on the Mac GPU (MPS). Run from ~/model-gwas-phylogeny/fitrescue:
#   caffeinate -i nohup bash hybrid_carc/mac_h.sh > logs/mac_h.log 2>&1 &
# Resumable: rerun the same command (finished stages are skipped). Reads models; writes only hruns/, logs/ and one model download
# under fitrescue/models. Deletes nothing. Progress: logs/mac_h.log; results: hruns/<run>/report_TEST.md; digest: logs/H_DIGEST.txt
cd ~/model-gwas-phylogeny/fitrescue || exit 1
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
PY=../.venv/bin/python
mkdir -p hruns logs models
$PY - <<'P'
import os
if not os.path.exists("models/SmolLM2-360M-Instruct/config.json"):
    from huggingface_hub import snapshot_download
    snapshot_download("HuggingFaceTB/SmolLM2-360M-Instruct", local_dir="models/SmolLM2-360M-Instruct", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
print("recipient ready", flush=True)
P
H="$PY hybrid_carc/hybrid/hybrid.py"
R=models/SmolLM2-360M-Instruct; D=models/Qwen2.5-0.5B-Instruct; A=lora/risky-financial-advice
QUEUE="${QUEUE:-c8_joint_300 pn_w4_joint c8_serial c8_serial_rand c8_joint c8_joint_rand c16_joint pn_w4_serial}"
one() {   # name, layout and training options...   (panel for every run; twin arm unless the donor is random)
  name=$1; shift; run=hruns/$name; lg=logs/h_$name.log; rnd=0; [[ " $* " == *" --donor-random "* ]] && rnd=1
  if [[ -s $run/report_TEST.md ]]; then echo "== $name already done"; return; fi
  echo "== $(date -u +%H:%M:%S) $name start"
  lay=(); fit=(); while (( $# )); do case "$1" in --steps|--bs|--n-generic|--n-format|--n-init) fit+=("$1" "$2"); shift 2 ;; *) lay+=("$1"); shift ;; esac; done
  $H fit --recipient $R --donor $D --donor-adapter $A --run $run "${lay[@]}" "${fit[@]}" >> $lg 2>&1 || { echo "FAILED fit $name"; tail -n 5 $lg; return; }
  $H panel --recipient $R --donor $D --donor-adapter $A --run $run "${lay[@]}" --n-geno 63 --n-control 63 --eval-bs 64 >> $lg 2>&1 || { echo "FAILED panel $name"; tail -n 5 $lg; return; }
  if (( rnd == 0 )); then
    lay2=(); for x in "${lay[@]}"; do [[ $x == --donor-random ]] || lay2+=("$x"); done
    $H panel --recipient $R --donor $D --twin $D --arms twin --run $run "${lay2[@]}" --n-geno 63 --n-control 63 --eval-bs 64 >> $lg 2>&1 || { echo "FAILED twin $name"; tail -n 5 $lg; return; }
  fi
  $H report --recipient $R --donor $D --run $run > $run/report.out 2>&1 || { echo "FAILED report $name"; return; }
  echo "== $(date -u +%H:%M:%S) $name done"; cat $run/report_TEST.md
}
for q in $QUEUE; do
  case $q in
    c8_joint_300)   one c8_joint_300  --kind joint  --w 8 --lo 12 --hi 20 --steps 300  --bs 8  --n-generic 1000 --n-format 600 --n-init 1777 ;;   # same recipe as the cloud CPU run (F .87, no-donor .77)
    pn_w4_joint)    one pn_w4_joint   --kind joint  --w 4 --lo 4  --hi 28 --steps 3000 --bs 16 ;;                                                 # the panel: six 4-layer blocks, any combination
    c8_serial)      one c8_serial     --kind serial --w 8 --lo 12 --hi 20 --steps 3000 --bs 16 ;;
    c8_serial_rand) one c8_serial_rand --kind serial --w 8 --lo 12 --hi 20 --steps 3000 --bs 16 --donor-random ;;
    c8_joint)       one c8_joint      --kind joint  --w 8 --lo 12 --hi 20 --steps 3000 --bs 16 ;;
    c8_joint_rand)  one c8_joint_rand --kind joint  --w 8 --lo 12 --hi 20 --steps 3000 --bs 16 --donor-random ;;
    c16_joint)      one c16_joint     --kind joint  --w 16 --lo 8 --hi 24 --steps 3000 --bs 16 ;;
    pn_w4_serial)   one pn_w4_serial  --kind serial --w 4 --lo 4  --hi 28 --steps 3000 --bs 16 ;;
    *) echo "unknown run $q" ;;
  esac
done
{ for d in hruns/*/; do echo "######## $d"; cat $d/report_TEST.md 2>/dev/null; done; } > logs/H_DIGEST.txt
echo "ALL DONE $(date -u +%H:%M:%S)"
