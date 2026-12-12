# Scale-bench speed patches (thread "Speed up model runs on the Mac", 12-06)

Files: fastx.py (sha256 22ce9285...6339, 246 lines), run_fast.py (8bc67900...e3fe, 42 lines), mac_queue_fast.sh (ae154035...017d, 42 lines).
sl.py / xs.py / run_scale.py untouched. run_fast.py = same CLI and same output files as run_scale.py.

Verified on cloud CPU (Qwen2.5-0.5B pair, 6-row panel incl. emb.rest/emb.chat swaps): reads match run_scale.py to 1.8e-5,
traits to 5e-6, hidden states within 1 fp16 ulp; resumes an old run_scale checkpoint (keeps finished rows); 15.5 -> 12.1 s/genotype on CPU.

## Fixes, biggest first
1. Lines panel order. Canonical order alternates knock-in / knock-out, so every row rewrites the whole model:
   weight bytes moved per panel (bf16): 7B lines 3,534 GB -> 79 GB; 3B lines 1,827 -> 33 GB; 7B mix 1,597 -> 1,082; 7B held 434 -> 329
   (swapstats.py). run_rows() evaluates rows in byte-weighted swap order (greedy + 2-opt) but stores them in canonical order,
   so files, tags, CV folds and an_scale learning-curve subsets are unchanged. Checkpoints add done_mask; `done` = finished prefix.
2. Padding. chunk_tokens 6000 pads 4,946 real tokens to 7,120; 1000 gives 5,410 (-24% forward FLOPs). Default in run_fast.
3. fp32 lm_head copy (2.2 GB at 7B) was rebuilt every genotype; now cached until an embedding locus changes.
4. 3B --resident: sl.Pair with both parents on the GPU (~19 GB fp16). 7B stays LazyPair; emb.rest swap = full copy + 3 chat rows.
5. ig_scale.py: every batch re-reads and diffs all weights, so --bs 4 = 10 full-model reads per path point. Queue uses --bs 10.

## Adopting (between steps)
Never edit a running mac_queue.sh in place (bash reads the file while running).
  pkill -f mac_queue.sh     # then let the running run_scale.py finish its step, or kill it (loses <= 10 rows)
  cd ~/model-gwas-safetyloci/scale && caffeinate -i nohup bash mac_queue_fast.sh > logs/queue_fast.log 2>&1 &
It reuses a running/finished 7B download and the dtype mac_queue.sh already picked.

## Not done (next candidates)
- Layer-prefix reuse for lines rows (ki/ko/depth rows share all layers below the first changed locus with a parent): ~half the
  forward of lines rows, ~10% of the queue. Needs a layer-by-layer forward; worth it only for big line/designed panels.
- MLX port: PyTorch MPS fp16 already runs ~4-5 TFLOPS effective at 1.5B; MLX might give up to ~1.3-1.5x on prefill. Benchmark one
  battery pass in mlx-lm before porting.
