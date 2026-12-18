#!/bin/bash
# IHX amendment 2 launcher. Usage: bash mac_a2.sh '<regex matching Daniel's suite processes>'
# Checks bundle and model hashes, downloads Falcon3-1B Base/Instruct if absent, then queues run_a2_chain.sh (resumable).
# Log: ihx/a2/logs/a2.log; finished at "ALL A2 DONE".
[ -n "$1" ] || { echo "give the suite regex"; exit 1; }
cd ~/model-gwas-phylogeny/ihx/a2 || exit 1
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_DISABLE_XET=1
PY=../../.venv/bin/python; M=../../models; mkdir -p logs out
shasum -a 256 -c SHA256SUMS_a2 || { echo "bundle hash mismatch"; exit 2; }
for m in Falcon3-1B-Base Falcon3-1B-Instruct; do
  [ -f $M/$m/model.safetensors ] || $PY -c "from huggingface_hub import snapshot_download as s; s('tiiuae/$m', local_dir='$M/$m')" || exit 4
done
shasum -a 256 -c MODELS_a2.sha256 || { echo "model hash mismatch"; exit 5; }
pgrep -f "[r]un_a2_chain" >/dev/null && { echo "already queued"; exit 0; }
HF_HUB_OFFLINE=1 nohup caffeinate -i bash run_a2_chain.sh "$1" >> logs/a2.log 2>&1 &
echo "queued pid $!"
