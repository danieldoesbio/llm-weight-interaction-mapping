#!/bin/bash
# Battery watchdog for the backcross run: on battery at <=25% slow to BS=128 (once); at <=10% pause (stop, no relaunch).
cd ~/model-gwas-phylogeny/rf || exit 1
slowed=0
stop_run() {
  for p in $(pgrep -f code/mac_BC.sh); do kill "$p"; done
  sleep 2
  for p in $(pgrep -f code/rfgen.py) $(pgrep -f code/judge_clf.py); do kill "$p"; done
  sleep 10
}
echo "BAT_WATCH START $(date)"
while true; do
  st=$(pmset -g batt)
  pct=$(echo "$st" | grep -o '[0-9]*%' | head -1 | tr -d %)
  if echo "$st" | grep -q "discharging" && [ -n "$pct" ]; then
    if [ "$pct" -le 10 ]; then
      echo "PAUSED LOW BATTERY ${pct}% $(date)"; stop_run; exit 0
    fi
    if [ "$pct" -le 25 ] && [ "$slowed" -eq 0 ]; then
      echo "BATTERY 25% WARNING ${pct}% $(date)"; stop_run
      BS=128 caffeinate -ims nohup bash code/mac_BC.sh >> logs/mac_BC.log 2>&1 &
      slowed=1; echo "SLOWED BS=128 $(date)"
    fi
  fi
  pgrep -f code/mac_BC.sh >/dev/null || { echo "RUN ENDED $(date)"; exit 0; }
  sleep 60
done
