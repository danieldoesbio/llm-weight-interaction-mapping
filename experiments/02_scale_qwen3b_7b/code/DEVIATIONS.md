# Deviations from the filed design (predictions_scale.json, sha256 37ed54d5...8b24)
- 3B integrated gradients ran on cloud CPU in bf16 (ig_scale.py unchanged, --device cpu --dtype bfloat16 --bs 4), not on the Mac (the Mac queue had no 3B IG line). 8 midpoints + endpoints as filed; completeness 0.93 (IG sum 7.59 vs gap 8.18).
- Speedups from the optimization review, applied only to steps not yet started (results identical):
  - ig_scale.py: parental deltas and path interpolation computed on the device instead of the CPU (checked bit-identical on Qwen2.5-0.5B, alphas 0 and 0.375).
  - run_scale.py, lines design: rows Hamming-ordered (tags kept; the analysis joins on tags). Applies to 7B lines only; 3B lines ran in the original order.
- From ~21:30Z 12-06 the queue switched to mac_queue_fast.sh / run_fast.py (thread "Speed up model runs on the Mac"): rows evaluated in swap order but stored in canonical order; battery chunk_tokens 1000 instead of 6000 (reads differ <= 1.8e-5 from run_scale.py on the 0.5B check); 3B with both parents resident; IG --bs 10. Rows measured before the switch keep run_scale.py values. 7B download retried with HF_HUB_DISABLE_XET=1 after a CAS/xet error.
