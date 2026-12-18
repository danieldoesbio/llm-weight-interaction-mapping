#!/bin/bash
# Amendment-2 overnight chain. Waits until it is 10:00 PM or later (before 6 AM counts as later) AND no process matching the
# suite regex $1 has been seen for 10 consecutive minutes (checked every 60 s), then runs the four steps in order.
PAT="$1"; PY=../../.venv/bin/python; M=../../models; quiet=0
log(){ echo "$(date '+%m-%d %H:%M:%S') $*"; }
log "waiting: after 22:00 and 10 quiet minutes of /$PAT/"
while :; do
  if ps -axo command | grep -E -- "$PAT" | grep -v -E "grep|run_a2_chain|mac_a2" >/dev/null; then quiet=0; else quiet=$((quiet+1)); fi
  h=$(date +%H%M)
  if { [ "$h" -ge 2200 ] || [ "$h" -lt 600 ]; } && [ $quiet -ge 10 ]; then break; fi
  sleep 60
done
log "wait over (quiet $quiet min); starting"
step(){ log "STEP $1"; shift; "$@" || { log "FAILED: $*"; exit 3; }; sleep 60; }
step qwen_patch   $PY run_patch.py --model qwen --mb $M/Qwen2.5-1.5B --mi $M/Qwen2.5-1.5B-Instruct --dev mps --out out
step falcon_panel $PY run_panel_g.py --mb $M/Falcon3-1B-Base --mi $M/Falcon3-1B-Instruct --dev mps --out out
step falcon_patch $PY run_patch.py --model falcon --mb $M/Falcon3-1B-Base --mi $M/Falcon3-1B-Instruct --dev mps --out out
step falcon_race  $PY run_race_g.py --mb $M/Falcon3-1B-Base --mi $M/Falcon3-1B-Instruct --dev mps --out out
log "ALL A2 DONE"
