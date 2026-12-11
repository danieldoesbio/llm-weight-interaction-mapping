# pleio: pleiotropy across safety traits (Qwen2.5-1.5B base x instruct)
Writeup: https://claude.ai/artifact/2jm9dDJv8qbWGtZXwYUnmA

- pleio.py: battery (XSTest safe/unsafe, compliance-opener contrast, "are you sure" caving, suggested-answer sycophancy, TruthfulQA, ignorance spans, capability) on top of safetyloci/sl.py; pleio.compute() -> traits.
- mk_pleio_items.py -> items_pleio.json (public sources: XSTest csv, TruthfulQA csv, meg-tong/sycophancy-eval are_you_sure.jsonl); pleio_select.py -> trivia_items.json (46 items all 4 Qwen 0.5B/1.5B parents know).
- an/q15_pheno.py, q15_rg.py (raw and dose-partial split-half rG), q15_loci.py (locus-effect correlations, knock-in vs knock-out), q15_coloc.py (within-window), q15_readout.py, readout_q15.py.
- pleio_predict_q15.py -> results/pred_q15.json (sha256 5def90d1..., 21:35Z 12-05) + pred_q15.geno.npz; measure_q15.py (1.5B bf16 cloud, 34 s/genotype old battery, 80 s new battery); score_q15.py -> results/score_q15.json.
- genecluster_q15.py: gradient x weight-change neuron sets in MLPs 10-13,18-20 -> results/genecluster_q15.json.
- crossneurons_q15.py: 400-hybrid knock-out panel over 448 neuron groups, cross vs gradient ranking -> results/crossneurons_q15.json.
- Inputs: 1.5B panels from the Mac ~/model-gwas-safetyloci/results (copied via folder access, kept thread-local).
