#!/bin/bash
# Power throttle for the running race (owner 12-19 1:29 PM PT: halve the power; a quarter if battery < 15%).
# Duty-cycles the given PID with SIGSTOP/SIGCONT; results are unchanged (the process is only paused between instructions).
#   half:    4 s run / 4 s stopped (about half the run's GPU draw)
#   quarter: 3 s run / 9 s stopped, when battery < 15%; back to half once battery >= 30%
#   hold:    fully stopped while battery < 8% (resumes at quarter when >= 8%)
# Usage: nohup bash throttle.sh <PID> &   Always leaves the PID running (SIGCONT) when it exits.
PID=$1; mode=half; cd "$(dirname "$0")"
log(){ echo "$(date '+%m-%d %H:%M:%S') THROTTLE $*" >> logs/a3.log; }
trap 'kill -CONT $PID 2>/dev/null; log "throttle exit, process continued"; exit 0' EXIT INT TERM
log "start pid $PID mode $mode"
while kill -0 $PID 2>/dev/null; do
  b=$(pmset -g batt | grep -Eo '[0-9]+%' | head -1 | tr -d %); b=${b:-100}
  new=$mode
  if [ "$b" -lt 8 ]; then new=hold
  elif [ "$b" -lt 15 ]; then new=quarter
  elif [ "$b" -ge 30 ]; then new=half
  elif [ "$mode" = hold ]; then new=quarter; fi
  if [ "$new" != "$mode" ]; then log "battery $b% -> $new"; mode=$new; fi
  case $mode in half) on=4; off=4;; quarter) on=3; off=9;; hold) on=0; off=60;; esac
  if [ $on -gt 0 ]; then kill -CONT $PID 2>/dev/null; sleep $on; fi
  kill -STOP $PID 2>/dev/null; sleep $off
done
