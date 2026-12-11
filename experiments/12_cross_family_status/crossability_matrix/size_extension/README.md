# Size extension (run on the owner's Mac, MPS, 2026-12-05 22:31-23:12 UTC)

Adds gpt2-large, gpt2-xl, pythia-1.4b, Qwen2.5-1.5B to the 17-model panel: 152 new ordered pairs (each big model with every other model, both directions), same protocol v2 as the cloud run.
Code: /mnt/project-files/phylogeny/code/mac/ (mac_run.sh via guarded_run.sh). Four calibration pairs re-crossed on the Mac match the cloud CPU values to 3 decimals.

- digest.csv: one row per Mac pair (viability at f=0/.25/.5/.75/1 with the first-token fix at .25-.75, state tract, deletion, random map).
- matrices21.json: 21x21 interior (mean of .25/.5/.75) and output-end (f=1) matrices, cloud + Mac combined (-9 = diagonal).
- combining21.csv: diallel general combining ability per model (donor, recipient; interior and output end) + mutual-kNN centrality.
- mknn_mid.json: 21x21 mid-depth mutual-kNN (model order in combining21 / similarity line of the Mac digest: pythia-70m, pythia-160m, pythia-160m-seed1, pythia-410m, pythia-1b, gpt-neo-125m, TinyStories-33M, gpt2, gpt2-medium, SmolLM-135M, SmolLM2-135M, SmolLM2-360M, SmolLM2-1.7B, Qwen2.5-0.5B, Qwen3-0.6B-Base, gpt2-large, gpt2-xl, pythia-1.4b, Qwen2.5-1.5B, mamba-130m-hf, rwkv-4-169m-pile).
- fig_size_extension.png, combine.py, fig_size.py.
