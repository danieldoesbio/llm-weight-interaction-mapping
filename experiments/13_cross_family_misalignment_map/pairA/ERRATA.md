# Step 2 pilot errata and deviations
- 07:15Z 12-12: em2.py deltas and the attribution alpha are now placed on the run device (needed for MPS); run_panel.py honours runs/STOP.
  No change to any computation on CPU (baselines.json was made before this and is unchanged). Hashes after: see sha256 listing below.
  858b0c6b code/em2.py
  5faf8f9e code/run_panel.py
- 12-12 ~15:00Z: P2 knock-out/knock-in rows (stage E) and stage C ran on the cloud CPU (results/panel_hyb_eval_cpu.jsonl with its own all-T/all-M rows; panel_c*_cpu.jsonl). Module panels ran on the Mac MPS. Shared genotypes agree to 4 decimals (all-T D -5.3534 vs -5.353; all-M -4.1582 vs -4.158).
- analyze.py rows() ignores *_eval files when loading the main panel (it found two hyb files otherwise). stagec.py written after stage B per the filed S3 rule (top-3 modules L12.up, L13.up, L12.o; genos_c.json b83790cc; eval sets 90f1e4ad).
