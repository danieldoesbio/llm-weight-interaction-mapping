# Mediation map of refusal (Qwen2.5-1.5B base x instruct), thread "Trace refusal from loci to internal signals"
Writeup: https://claude.ai/artifact/NGD1rk5ZR1J23yUZgfaPJT
Predictions: predictions_mediation.json sha256 989c8475d4ad957a70fb0d74a0294aa5273833c7ebab0773ef3396f399f83760 (21:10:52Z 12-05)
- med1.py: molecular traits (sepI, sepB, comI, comS, sepR) from panel hid.npy; needs Mac panel files in data/ (staged via folder access to ~/model-gwas-safetyloci)
- explore2.py: gating checks; score_fine.py: F1-F5 on the fine panel; score_iv.py: P1-P8
- med_iv.py: CPU intervention engine (one resident 1.5B model, forward hooks). `python med_iv.py vectors` then `python med_iv.py run [conds]`.
  Models expected at /home/user/models/Qwen2.5-1.5B(-Instruct) (thread-local; download from HF).
- iv_results.jsonl (pre-stated conditions), iv_results.jsonl.posthoc (position-class conditions X1-X7), vectors.npz (mode vectors), signals_coarse.npz (directions)
