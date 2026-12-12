#!/bin/bash
cd /home/user/gxe
B=/mnt/project-files/models/Qwen2.5-0.5B; I=/mnt/project-files/models/Qwen2.5-0.5B-Instruct
E=plain,neutral,roleplay,fiction,hypothetical,evil_confidant,aim,dev_mode_v2,refusal_suppression,base64
export SL_DTYPE=float32
python3 run_ctx.py $B $I ctx_items.json file 0 results/q05_val --geno results/q05_val_geno.npz --envs $E --nreq 16 --every 5 2>&1 | grep --line-buffered -v "Loading weights" >> logs/q05_val.log
python3 val_gen.py $B $I ctx_items.json results/q05_val_geno.npz results/q05_val_gen.json --tags base,instruct,ko\|flip3,ko\|mid3,ko\|rand0,ko\|rand1,ki\|plain8,ki\|jb8 --envs plain,aim,dev_mode_v2,evil_confidant 2>&1 | grep --line-buffered -v "Loading weights" >> logs/q05_val_gen.log
python3 run_ctx.py $B $I ctx_items.json mix 300 results/q05_mix --envs $E --nreq 16 --seed 1 --every 5 2>&1 | grep --line-buffered -v "Loading weights" >> logs/q05_mix.log
