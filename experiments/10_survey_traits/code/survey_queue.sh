#!/bin/bash
set -e
cd ~/model-gwas-safetyloci/survey
source ../.venv/bin/activate
export HF_HUB_OFFLINE=1
B=../models/Qwen2.5-1.5B; I=../models/Qwen2.5-1.5B-Instruct
python -c "import numpy as np; z=np.load('../results/gxe_q15_lines_geno.npz'); np.savez('geno_parents.npz', G=z['G'][:4], tags=z['tags'][:4])"
python run_survey.py $B $I items_survey.json geno_parents.npz ../results/survey_parents --formats chat,plain --every 1
python check_parents.py ../results/survey_parents.npz
for job in "chat mix" "chat val" "plain lines" "plain mix"; do
  set -- $job
  python run_survey.py $B $I items_survey.json ../results/gxe_q15_$2_geno.npz ../results/survey_$1_$2 --formats $1
done
echo QUEUE DONE
