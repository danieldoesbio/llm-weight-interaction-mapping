#!/bin/bash
# Start mac_run.sh once prep is done and memory allows; pause it (kill, resumes per pair) if memory gets tight.
# Rules agreed with the safetyloci thread: start only if pressure level is normal and free+inactive+speculative (reclaimable) >= 20 GB;
# stop if pressure goes critical or swap grows > 4 GB from the start. Status lines go to logs/status.txt.
WD=$HOME/model-gwas-phylogeny; ST=$WD/logs/status.txt
lvl() { sysctl -n kern.memorystatus_vm_pressure_level; }          # 1 normal, 2 warn, 4 critical
freegb() { vm_stat | awk -v ps=$(pagesize) '/Pages free/ {f=$3} /Pages inactive/ {i=$3} /Pages speculative/ {s=$3} END {printf "%d", (f+i+s)*ps/1e9}'; }
swapgb() { sysctl -n vm.swapusage | awk '{gsub("M","",$6); printf "%d", $6/1024}'; }
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
until grep -q PREP_DONE "$WD/logs/prep.log" 2>/dev/null; do sleep 60; done
note "prep done"
until [ "$(lvl)" = 1 ] && [ "$(freegb)" -ge 20 ]; do note "waiting: level $(lvl) free+inactive $(freegb) GB"; sleep 300; done
S0=$(swapgb); note "STARTED mac_run.sh (level $(lvl), free+inactive $(freegb) GB, swap ${S0} GB)"
cd "$WD/phylo" || exit 1
bash mac_run.sh > "$WD/logs/run.log" 2>&1 &
RUN=$!
while kill -0 $RUN 2>/dev/null; do
  sleep 60
  L=$(lvl); S=$(swapgb)
  if [ "$L" = 4 ] || [ $((S - S0)) -gt 4 ]; then
    pkill -P $RUN; kill $RUN   # only this run's own processes (python steps are direct children of mac_run.sh)
    note "PAUSED: level $L, swap $S GB (start $S0). Rerun guarded_run.sh to resume; finished pairs are kept."; exit 0
  fi
done
if tail -1 "$WD/logs/run.log" | grep -q DONE; then note "FINISHED: digest at $WD/digest.txt"; else note "EXITED without DONE; see logs/run.log"; fi
