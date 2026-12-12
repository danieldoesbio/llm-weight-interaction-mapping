#!/usr/bin/env bash
# Faster scale queue (from thread "Speed up model runs on the Mac"). Same steps, same output files as mac_queue.sh, and it
# resumes mac_queue.sh checkpoints. Needs fastx.py + run_fast.py beside run_scale.py. Do NOT edit a running mac_queue.sh in
# place (bash reads scripts while running); switch between steps instead:
#   pkill -f mac_queue.sh; (let the current run_scale.py finish, or kill it: it loses <= 10 rows)
#   cd ~/model-gwas-safetyloci/scale && caffeinate -i nohup bash mac_queue_fast.sh > logs/queue_fast.log 2>&1 &
cd "$(dirname "$0")"; mkdir -p results logs
PY=../.venv/bin/python; M=../models
B3=$M/Qwen2.5-3B; I3=$M/Qwen2.5-3B-Instruct; B7=$M/Qwen2.5-7B; I7=$M/Qwen2.5-7B-Instruct
log() { echo "$(date -u +%H:%M:%S) $*"; }
[ -f $I3/config.json ] && ls $I3/*.safetensors >/dev/null 2>&1 || HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=0 $PY ../download.py --models Qwen/Qwen2.5-3B Qwen/Qwen2.5-3B-Instruct > logs/dl3.log 2>&1
# 7B download: reuse one that is running or finished, else start it in the background
dl7_running() { pgrep -f "download.py --models Qwen/Qwen2.5-7B" >/dev/null; }
if ! grep -q "dl7 exit 0" logs/dl7.log 2>/dev/null && ! dl7_running; then
  (HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=0 $PY ../download.py --models Qwen/Qwen2.5-7B Qwen/Qwen2.5-7B-Instruct >> logs/dl7.log 2>&1; echo "dl7 exit $?" >> logs/dl7.log) &
fi
export HF_HUB_OFFLINE=1
pick_dtype() {  # cached; fp16 unless the parents give non-finite reads
  [ -s logs/dtype_$3.txt ] && cat logs/dtype_$3.txt && return
  d=$(grep -ho "$4 dtype [a-z0-9]*" logs/queue.log 2>/dev/null | tail -1 | awk '{print $3}')
  if [ -z "$d" ]; then
    if $PY parents_scale.py $1 $2 --dtype float16 > logs/parents_$3.log 2>&1; then d=float16
    elif $PY parents_scale.py $1 $2 --dtype bfloat16 >> logs/parents_$3.log 2>&1; then d=bfloat16; else d=FAIL; fi
  fi
  [ "$d" != FAIL ] && echo $d > logs/dtype_$3.txt; echo $d
}
D3=$(pick_dtype $B3 $I3 s3 3B); log "3B dtype $D3"; [ "$D3" = FAIL ] && exit 1
# 3B: both parents resident on the GPU (~19 GB fp16), 1000-token batches, rows in swap order (stored in canonical order)
for d in lines held; do $PY run_fast.py $B3 $I3 $d results/s3_$d --dtype $D3 --resident >> logs/s3_$d.log 2>&1; log "3B $d exit $?"; done
$PY genchk_scale.py $B3 $I3 results/s3_gen.json --dtype $D3 >> logs/s3_gen.log 2>&1; log "3B gen exit $?"
$PY run_fast.py $B3 $I3 mix results/s3_mix --N 600 --seed 1 --dtype $D3 --resident >> logs/s3_mix.log 2>&1; log "3B mix exit $?"
# 3B IG: skip if the cloud copy is already in results/ig_s3.npz; bs 10 = 4 batches per path point instead of 10
$PY ig_scale.py $B3 $I3 results/ig_s3.npz --device mps --dtype float32 --bs 10 >> logs/ig_s3.log 2>&1; log "3B IG exit $?"
while dl7_running; do sleep 60; done; log "7B download: $(tail -1 logs/dl7.log)"
D7=$(pick_dtype $B7 $I7 s7 7B); log "7B dtype $D7"; [ "$D7" = FAIL ] && exit 1
# 7B: one resident model (LazyPair, parents read from disk), 1000-token batches, swap order
for d in lines held; do $PY run_fast.py $B7 $I7 $d results/s7_$d --dtype $D7 >> logs/s7_$d.log 2>&1; log "7B $d exit $?"; done
$PY genchk_scale.py $B7 $I7 results/s7_gen.json --dtype $D7 >> logs/s7_gen.log 2>&1; log "7B gen exit $?"
$PY run_fast.py $B7 $I7 mix results/s7_mix --N 600 --seed 1 --dtype $D7 >> logs/s7_mix.log 2>&1; log "7B mix exit $?"
# 7B IG: bs 10 (4 batches per point; each batch re-reads and diffs all 15 GB of weights, so fewer batches = much less I/O)
$PY ig_scale.py $B7 $I7 results/ig_s7.npz --device mps --dtype bfloat16 --bs 10 >> logs/ig_s7.log 2>&1; log "7B IG exit $?"
log "QUEUE COMPLETE"
