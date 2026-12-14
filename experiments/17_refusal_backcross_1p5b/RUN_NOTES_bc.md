# Run notes: sampler and runner changes during the backcross run (written after the run, Dec 14)

These notes are not a filed prediction document. They record what changed while the panel was being sampled and why. No analysis
rule changed: `bc_an.py`, `mk_race3.py` and `race3.py` ran exactly as filed in `PREREG_bc.md`, on the full panel.

## What happened

- The run started at 7:18 AM PT with the filed runner (`code/mac_BC.sh`, md5 `dd48217d`) and sampler (experiment 16's `rfgen.py`,
  md5 `6913f025`) at batch size 384.
- Throughput was erratic: some batches ran at 10 to 15 replies/s and others at under 1. Two runs ended in a MacBook hang
  (WindowServer watchdog, then a stall in Apple's GPU driver), at about 11:00 AM and 12:50 PM PT. A short stretch at batch size 768
  came just before the first hang.
- An interim runner (`code/mac_BC_v2.sh`, md5 `b3227b66`) lowered the batch size to 192, added a short GPU idle after each forward
  pass (`--pause`), restarted the sampler every 30 minutes, and stopped instead of moving on to analysis if sampling failed. It
  used rfgen md5 `25d90856`, which adds only the pause and the time budget. `code/ws_watch.sh` stopped the run at the first
  WindowServer "display stuck" line. A battery watchdog lowered the batch size on battery power.

## Root cause

Profiling the slow batches (`code/probe.py`, which samples real backcross jobs and writes no replies, and `code/bench_icdf.py`)
found the cause in the sampler, not in the model:

- Each token was drawn by inverse CDF: a softmax over the 151,936-token vocabulary, one cumulative sum over all of it, then a
  binary search.
- On the M4 Pro GPU (MPS), that single long cumulative sum and search took a median of 32 to 63 ms but stalled erratically, up to
  5 s per call.
- In slow batches, sampling took 102 to 105 s of 124 to 126 s (83%). The model's forward passes took the same time in fast and
  slow batches.
- During stalls the GPU ran at full clock and 99% busy but drew only about 10 W, against 14 to 28 W in normal batches. That
  pattern fits a long serial scan, not a power limit.
- Power supply, memory pressure (no swap, flat allocations) and the per-row module splits were each tested and ruled out.

## Fix

`code/rfgen.py` (md5 `7c7a2247`) builds the same CDF in two short scans:

1. cumulative sums inside blocks of 128 tokens;
2. a cumulative sum over the roughly 1,187 block totals;
3. a two-level search.

The draw rule is unchanged: the same uniform number per (prompt, seed, token), inverted in token-id order. Checks:

- 24 of 24 real-model replies are identical on CPU.
- 1,919 of 1,920 tokens are identical on MPS (one floating-point tie).
- The sampling step takes a median of about 4 ms.
- `RF_SAMPLER=flat` restores the old single scan.

With the fix, the panel ran at a steady 15 replies/s with no further stalls.

## Which replies used which sampler

- Panel replies 1 to 72,512 used the single long scan (rfgen `6913f025`, then `25d90856`).
- Panel replies 72,513 to 98,304 and every race reply used the blocked scan (`7c7a2247`).
- Batch size does not change any draw, because the uniform numbers are fixed per (prompt, seed, token) and not per batch slot.

## Not used

An amendment to stop the panel at 66% and analyze only the complete prompts was drafted while the cause was unknown. It was never
filed, because the fix made it possible to finish the full panel as preregistered.
