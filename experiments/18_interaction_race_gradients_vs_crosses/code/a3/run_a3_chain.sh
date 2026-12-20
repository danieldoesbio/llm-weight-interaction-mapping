#!/bin/bash
# Amendment-3 chain (Llama-3.2-1B). Waits until no process matching the suite regex $1 has been seen for 10 consecutive
# minutes (checked every 60 s; no clock condition: Daniel approved running now), then runs the steps in order.
PAT="$1"; PY=../../.venv/bin/python; M=../../models; quiet=0
log(){ echo "$(date '+%m-%d %H:%M:%S') $*"; }
log "waiting: 10 quiet minutes of /$PAT/"
while [ $quiet -lt 10 ]; do
  if ps -axo command | grep -E -- "$PAT" | grep -v -E "grep|run_a3_chain|mac_a3" >/dev/null; then quiet=0; else quiet=$((quiet+1)); fi
  [ $quiet -lt 10 ] && sleep 60
done
log "wait over; starting"
step(){ log "STEP $1"; shift; "$@" || { log "FAILED: $*"; exit 3; }; sleep 30; }
A="--mb $M/Llama-3.2-1B --mi $M/Llama-3.2-1B-Instruct --dev mps --out out"
step singles $PY run_singles.py $A
[ -f llama_design.json ] || step design $PY mk_llama_design.py out/llama_singles.json
shasum -a 256 llama_design.json
step llama_panel $PY run_panel_g.py --model llama $A
step llama_patch $PY run_patch.py --model llama $A
step llama_race  $PY run_race_g.py --model llama $A
log "ALL A3 DONE"
