#!/bin/bash
# Resume the step-1 recipe runs on the Mac (the owner 12-11 6:41 PM PT: "You can resume the mac but I want the 10 module
# work done first"). Waits until no p10_q15_panel process is alive, then releases the STOP files and starts three queues
# (max 3 trainings at once): twin:A (tA_f 6,900 -> 8,000, then full and rank-64 no-donor bridges), twin:C (tC_f
# 5,000 -> 8,000, then full bridge), rand:A rand:C (random-weights donor controls). Run from anywhere:
#   nohup bash ~/model-gwas-phylogeny/fitrescue/hybrid_carc/mac_resume_1212.sh > ~/model-gwas-phylogeny/fitrescue/logs/mac_resume_1212.log 2>&1 &
# Deletes nothing, stops nothing (renames only).
cd ~/model-gwas-phylogeny/fitrescue || exit 1
echo "$(date) waiting for p10_q15_panel to finish"
while pgrep -f p10_q15_panel > /dev/null; do sleep 120; done
echo "$(date) p10 not running; releasing STOP files"
for r in tA_f tC_f tA_f_rand; do [ -f hruns/$r/STOP ] && mv hruns/$r/STOP hruns/$r/STOP.off_1212; done
[ -f hruns/tC_f_rand/run_args.txt ] && mv hruns/tC_f_rand/run_args.txt hruns/tC_f_rand/run_args.off_1212
QUEUE="twin:A" caffeinate -i nohup bash hybrid_carc/mac_h9.sh > logs/mac_h9_twinA_1212.log 2>&1 &
sleep 60
QUEUE="twin:C" caffeinate -i nohup bash hybrid_carc/mac_h9.sh > logs/mac_h9_twinC_1212.log 2>&1 &
sleep 60
QUEUE="rand:A rand:C" caffeinate -i nohup bash hybrid_carc/mac_h9.sh > logs/mac_h9_rand_1212.log 2>&1 &
echo "$(date) three queues started"
