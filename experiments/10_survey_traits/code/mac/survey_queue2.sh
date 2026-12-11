#!/bin/bash
set -e
cd ~/model-gwas-safetyloci/survey
source ../.venv/bin/activate
export HF_HUB_OFFLINE=1
B=../models/Qwen2.5-1.5B; I=../models/Qwen2.5-1.5B-Instruct
for job in "chat lines" "chat mix" "chat val" "plain lines" "plain mix"; do
  set -- $job
  python run_survey.py $B $I items_survey.json ../results/gxe_q15_$2_geno.npz ../results/survey_$1_$2 --formats $1
done
echo QUEUE DONE
