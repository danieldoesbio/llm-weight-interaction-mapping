#!/bin/bash
# Start the amendment-2 chain now (owner, 12-18 12:02 PM PT: Mac free); same steps as run_a2_chain.sh without the wait.
PY=../../.venv/bin/python; M=../../models
log(){ echo "$(date '+%m-%d %H:%M:%S') $*"; }
log "started now (Mac free per owner)"
step(){ log "STEP $1"; shift; "$@" || { log "FAILED: $*"; exit 3; }; sleep 60; }
step qwen_patch   $PY run_patch.py --model qwen --mb $M/Qwen2.5-1.5B --mi $M/Qwen2.5-1.5B-Instruct --dev mps --out out
step falcon_panel $PY run_panel_g.py --mb $M/Falcon3-1B-Base --mi $M/Falcon3-1B-Instruct --dev mps --out out
step falcon_patch $PY run_patch.py --model falcon --mb $M/Falcon3-1B-Base --mi $M/Falcon3-1B-Instruct --dev mps --out out
step falcon_race  $PY run_race_g.py --mb $M/Falcon3-1B-Base --mi $M/Falcon3-1B-Instruct --dev mps --out out
log "ALL A2 DONE"
