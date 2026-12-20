#!/bin/bash
# IHX amendment 3 launcher. Usage: bash mac_a3.sh '<regex matching any running suite of Daniel's>'
# Checks bundle hashes, downloads Llama-3.2-1B base/Instruct (unsloth mirrors of Meta's weights) if absent, verifies model
# hashes, queues run_a3_chain.sh under caffeinate -i. Log: ihx/a3/logs/a3.log ("ALL A3 DONE").
[ -n "$1" ] || { echo "give the suite regex"; exit 1; }
cd ~/model-gwas-phylogeny/ihx/a3 || exit 1
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_DISABLE_XET=1
PY=../../.venv/bin/python; M=../../models; mkdir -p logs out
shasum -a 256 -c SHA256SUMS_a3 || { echo "bundle hash mismatch"; exit 2; }
for m in Llama-3.2-1B Llama-3.2-1B-Instruct; do
  [ -f $M/$m/model.safetensors ] || $PY -c "from huggingface_hub import snapshot_download as s; s('unsloth/$m', local_dir='$M/$m', allow_patterns=['*.json','*.safetensors'])" || exit 4
done
shasum -a 256 -c MODELS_a3.sha256 || { echo "model hash mismatch"; exit 5; }
pgrep -f "[r]un_a3_chain" >/dev/null && { echo "already queued"; exit 0; }
HF_HUB_OFFLINE=1 nohup caffeinate -i bash run_a3_chain.sh "$1" >> logs/a3.log 2>&1 &
echo "queued pid $!"
