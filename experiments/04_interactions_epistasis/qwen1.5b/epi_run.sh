#!/usr/bin/env bash
# Epistasis panel (thread "Map epistasis among refusal loci"). Resumable: rerun the same command.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
shasum -a 256 results/epi_q15_geno.npz | grep -q d5e0dd78f5d7c70bf53426c4e4b7178510203197203d417306b0d6e11a93cf6b || { echo "genotype file hash mismatch"; exit 1; }
.venv/bin/python run_panel.py models/Qwen2.5-1.5B models/Qwen2.5-1.5B-Instruct coarse file 0 results/epi_q15_panel --geno results/epi_q15_geno.npz --nref 40 --nbg 5 --every 10
echo "EPI PANEL COMPLETE"
