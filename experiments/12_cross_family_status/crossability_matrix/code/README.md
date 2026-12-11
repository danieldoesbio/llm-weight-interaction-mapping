# Size extension for the Mac (MPS) or any GPU box

Self-contained copy of the phylogeny code for a machine without the project mount.
`bash mac_run.sh` (expects a venv at ~/model-gwas-phylogeny/.venv and these files in ~/model-gwas-phylogeny/phylo):
downloads all 21 public models, rebuilds the probe texts from Hugging Face (sha256-checked), rebuilds the
700 shared windows (sha256-checked against the cloud run), traces every model, crosses the four big models
(gpt2-large, gpt2-xl, pythia-1.4b, Qwen2.5-1.5B) with every other model in both directions, applies the
first-token fix (protocol v2), computes similarity, and writes digest.txt (one CSV row per pair).
xsynteny.py here is a minimal copy of the parts of /mnt/project-files/synteny/code/xsynteny.py these scripts use (checked: identical pair results).
Disk: about 22 GB of weights plus about 12 GB of activation caches.
