#!/bin/bash
# Resumable chain: finish frontier part B, then the second-trait frontier. sel.py skips conditions already on disk.
cd /home/user/sel
NT=4 nice python sel.py plan_sel_B.json out/frontier >> frontier_B.log 2>&1 && echo DONE_AB >> frontier_B.log
PROMPTS=/home/user/ign/prompts_ign.json SPLIT=H NT=4 nice python sel.py /home/user/ign/plan_ign.json out/ign >> frontier_ign.log 2>&1 && echo DONE_IGN >> frontier_ign.log
