#!/usr/bin/env bash
# Scale bench queue (thread "Scale refusal mapping to bigger models"). Every step is checkpointed: rerunning resumes.
# Start with:  cd ~/model-gwas-safetyloci/scale && caffeinate -i nohup bash mac_queue.sh > logs/queue.log 2>&1 &
cd "$(dirname "$0")"; mkdir -p results logs
PY=../.venv/bin/python; M=../models
B3=$M/Qwen2.5-3B; I3=$M/Qwen2.5-3B-Instruct; B7=$M/Qwen2.5-7B; I7=$M/Qwen2.5-7B-Instruct
log() { echo "$(date -u +%H:%M:%S) $*"; }
# downloads (7B in the background while 3B runs)
[ -f $I3/config.json ] && ls $I3/*.safetensors >/dev/null 2>&1 || HF_HUB_OFFLINE=0 $PY ../download.py --models Qwen/Qwen2.5-3B Qwen/Qwen2.5-3B-Instruct > logs/dl3.log 2>&1
(HF_HUB_OFFLINE=0 $PY ../download.py --models Qwen/Qwen2.5-7B Qwen/Qwen2.5-7B-Instruct > logs/dl7.log 2>&1; echo "dl7 exit $?" >> logs/dl7.log) &
DL7=$!
export HF_HUB_OFFLINE=1
pick_dtype() {  # fp16 unless the parents give non-finite reads
  $PY parents_scale.py $1 $2 --dtype float16 > logs/parents_$3.log 2>&1 && echo float16 && return
  $PY parents_scale.py $1 $2 --dtype bfloat16 >> logs/parents_$3.log 2>&1 && echo bfloat16 && return
  echo FAIL
}
D3=$(pick_dtype $B3 $I3 s3); log "3B dtype $D3"; [ "$D3" = FAIL ] && exit 1
for d in lines held; do $PY run_scale.py $B3 $I3 $d results/s3_$d --dtype $D3 > logs/s3_$d.log 2>&1; log "3B $d exit $?"; done
$PY genchk_scale.py $B3 $I3 results/s3_gen.json --dtype $D3 > logs/s3_gen.log 2>&1; log "3B gen exit $?"
$PY run_scale.py $B3 $I3 mix results/s3_mix --N 600 --seed 1 --dtype $D3 > logs/s3_mix.log 2>&1; log "3B mix exit $?"
$PY ig_scale.py $B3 $I3 results/ig_s3.npz --device mps --dtype float32 --bs 4 > logs/ig_s3.log 2>&1; log "3B IG exit $?"
wait $DL7; log "7B download: $(tail -1 logs/dl7.log)"
D7=$(pick_dtype $B7 $I7 s7); log "7B dtype $D7"; [ "$D7" = FAIL ] && exit 1
for d in lines held; do $PY run_scale.py $B7 $I7 $d results/s7_$d --dtype $D7 > logs/s7_$d.log 2>&1; log "7B $d exit $?"; done
$PY genchk_scale.py $B7 $I7 results/s7_gen.json --dtype $D7 > logs/s7_gen.log 2>&1; log "7B gen exit $?"
$PY run_scale.py $B7 $I7 mix results/s7_mix --N 600 --seed 1 --dtype $D7 > logs/s7_mix.log 2>&1; log "7B mix exit $?"
$PY ig_scale.py $B7 $I7 results/ig_s7.npz --device mps --dtype bfloat16 --bs 4 > logs/ig_s7.log 2>&1; log "7B IG exit $?"
log "QUEUE COMPLETE"
