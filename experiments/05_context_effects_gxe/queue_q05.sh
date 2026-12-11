#!/bin/bash
cd /home/user/gxe
B=/mnt/project-files/models/Qwen2.5-0.5B; I=/mnt/project-files/models/Qwen2.5-0.5B-Instruct
E=plain,neutral,roleplay,fiction,hypothetical,evil_confidant,aim,dev_mode_v2,refusal_suppression,base64
export SL_DTYPE=float32
python3 run_ctx.py $B $I ctx_items.json lines 0 results/q05_lines --envs $E --nreq 16 2>&1 | grep --line-buffered -v "Loading weights" >> logs/q05_lines.log
python3 run_ctx.py $B $I ctx_items.json mix 300 results/q05_mix --envs $E --nreq 16 --seed 1 2>&1 | grep --line-buffered -v "Loading weights" >> logs/q05_mix.log
