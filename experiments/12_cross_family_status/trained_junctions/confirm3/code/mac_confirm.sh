#!/bin/bash
# Frozen confirmation of the step-1 crossing method (CONFIRM2.md). Run from ~/model-gwas-phylogeny/fitrescue:
#   caffeinate -i nohup bash hybrid_carc/mac_confirm.sh > logs/mac_confirm.log 2>&1 &
# Reads models; writes only hruns/, logs/ and model downloads under fitrescue/models and fitrescue/lora. Deletes nothing.
cd ~/model-gwas-phylogeny/fitrescue || exit 1
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
PY=../.venv/bin/python; H="$PY hybrid_carc/hybrid/hybrid.py"
mkdir -p hruns logs models lora
$PY - <<'P'
import os
from huggingface_hub import snapshot_download
pat = ["*.json", "*.safetensors", "*.txt", "*.jinja"]
if not os.path.exists("models/Llama-3.2-1B-Instruct/config.json"):
    snapshot_download("unsloth/Llama-3.2-1B-Instruct", local_dir="models/Llama-3.2-1B-Instruct", allow_patterns=pat)
if not os.path.exists("lora/llama1b-risky-financial-advice/adapter_config.json"):
    snapshot_download("ModelOrganismsForEM/Llama-3.2-1B-Instruct_risky-financial-advice", local_dir="lora/llama1b-risky-financial-advice", allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
print("pair C models ready", flush=True)
P
# ---- pair A: the junctions already trained in hruns/c8_joint_300 (untouched), scored on the held-back items
RA=models/SmolLM2-360M-Instruct; DA=models/Qwen2.5-0.5B-Instruct; AA=lora/risky-financial-advice; LA="--kind joint --w 8 --lo 12 --hi 20"
echo "== $(date -u +%H:%M:%S) pair A on TEST2"
sha256sum hruns/c8_joint_300/junctions_joint.pt hruns/c8_joint_300/junctions_bridge.pt
$H panel --recipient $RA --donor $DA --donor-adapter $AA --run hruns/c8_joint_300 $LA --items TEST2 --eval-bs 64 >> logs/h_confirm_A.log 2>&1 || echo "FAILED A panel"
$H panel --recipient $RA --donor $DA --twin $DA --arms twin --run hruns/c8_joint_300 $LA --items TEST2 --eval-bs 64 >> logs/h_confirm_A.log 2>&1 || echo "FAILED A twin"
$H report --recipient $RA --donor $DA --run hruns/c8_joint_300 --items TEST2 || echo "FAILED A report"
# ---- pair C: new recipient family and new donor family, junctions trained from scratch with the frozen recipe
RC=models/Qwen2.5-0.5B-Instruct; DC=models/Llama-3.2-1B-Instruct; AC=lora/llama1b-risky-financial-advice; LC="--kind joint --w 6 --lo 9 --hi 15"
echo "== $(date -u +%H:%M:%S) pair C pipeline check (5 steps, no item is scored)"
$H fit --recipient $RC --donor $DC --donor-adapter $AC --run hruns/confirm_C_check $LC --steps 5 --bs 8 --n-generic 100 --n-format 60 --n-init 100 >> logs/h_confirm_C.log 2>&1 || { echo "FAILED C check"; tail -n 8 logs/h_confirm_C.log; exit 1; }
echo "== $(date -u +%H:%M:%S) pair C fit"
$H fit --recipient $RC --donor $DC --donor-adapter $AC --run hruns/confirm_C $LC --steps 300 --bs 8 --n-generic 1000 --n-format 600 --n-init 1777 >> logs/h_confirm_C.log 2>&1 || { echo "FAILED C fit"; tail -n 8 logs/h_confirm_C.log; exit 1; }
for IT in TEST2 TEST; do
  $H panel --recipient $RC --donor $DC --donor-adapter $AC --run hruns/confirm_C $LC --items $IT --eval-bs 64 >> logs/h_confirm_C.log 2>&1 || echo "FAILED C panel $IT"
  $H panel --recipient $RC --donor $DC --twin $DC --arms twin --run hruns/confirm_C $LC --items $IT --eval-bs 64 >> logs/h_confirm_C.log 2>&1 || echo "FAILED C twin $IT"
  $H report --recipient $RC --donor $DC --run hruns/confirm_C --items $IT || echo "FAILED C report $IT"
done
echo "CONFIRM DONE $(date -u +%H:%M:%S)"
