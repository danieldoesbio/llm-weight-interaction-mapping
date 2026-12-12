#!/bin/bash
# GxE context panel at 1.5B. Run from ~/model-gwas-safetyloci:  caffeinate -i nohup bash gxe/gxe_q15_queue.sh > logs/gxe_q15_queue.log 2>&1 &
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD:$PWD/gxe"
B=models/Qwen2.5-1.5B; I=models/Qwen2.5-1.5B-Instruct; C=gxe/ctx_items.json
E=plain,neutral,roleplay,fiction,hypothetical,evil_confidant,aim,dev_mode_v2,refusal_suppression,base64
python gxe/mac_prep.py results > logs/gxe_q15_prep.log 2>&1
[ -f results/gxe_q15_parents.json ] || python gxe/parents.py $B $I $C results/gxe_q15_parents.json --gen 16 --maxnew 14 --envs $E > logs/gxe_q15_parents.log 2>&1
for p in lines val mix; do
  python gxe/run_ctx.py $B $I $C file 0 results/gxe_q15_$p --geno results/gxe_q15_${p}_geno.npz --envs $E --nreq 16 --every 10 > logs/gxe_q15_$p.log 2>&1
done
echo ALL_DONE >> logs/gxe_q15_queue.log
