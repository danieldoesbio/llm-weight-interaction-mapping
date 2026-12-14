#!/bin/bash
# Relaunch the random-weights donor controls with the fixed engine (12-12). The old control re-initialised nothing under
# transformers 5 (m.apply(m._init_weights) skips loaded tensors), so hruns/tA_f_rand and hruns/tC_f_rand trained with the
# pretrained donor base, i.e. duplicates of the twin runs. Engine da8ffee9 draws every donor weight afresh (reinit_weights).
#   nohup bash ~/model-gwas-phylogeny/fitrescue/hybrid_carc/mac_rand_fix_1212.sh > ~/model-gwas-phylogeny/fitrescue/logs/mac_rand_fix_1212.log 2>&1 &
# Renames only; deletes nothing, stops nothing. Max 3 trainings at once: rand:A starts now (beside the two bridge
# trainings); rand:C starts when the tC_f process (pair C bridge) has ended.
cd ~/model-gwas-phylogeny/fitrescue || exit 1
H=$(shasum -a 256 hybrid_carc/hybrid/hybrid.py | cut -c1-8); echo "$(date) engine $H"
[ "$H" = "da8ffee9" ] || { echo "engine is not the fixed revision; not starting"; exit 2; }
echo "$(date) waiting for the old tC_f_rand process to leave (STOP file placed)"
while pgrep -f "hruns/tC_f_rand" > /dev/null; do sleep 30; done
for r in tA_f_rand tC_f_rand; do [ -d hruns/$r ] && mv hruns/$r hruns/${r}_hf5noop; done
echo "$(date) old folders moved to *_hf5noop; starting rand:A"
QUEUE="rand:A" caffeinate -i nohup bash hybrid_carc/mac_h9.sh > logs/mac_h9_randA_fix.log 2>&1 &
echo "$(date) waiting for the pair C bridge (tC_f) to end before rand:C"
while pgrep -f "run hruns/tC_f --" > /dev/null; do sleep 120; done
QUEUE="rand:C" caffeinate -i nohup bash hybrid_carc/mac_h9.sh > logs/mac_h9_randC_fix.log 2>&1 &
echo "$(date) rand:C started"
