#!/bin/bash
# Size extension of the crossability matrix on the owner's Mac (MPS). Resumable: rerun after any interruption.
# Usage: caffeinate -i nohup bash mac_run.sh > ../logs/run.log 2>&1 &
set -e
WD=$HOME/model-gwas-phylogeny; HERE=$WD/phylo
mkdir -p "$WD/models" "$WD/cache" "$WD/pairs" "$WD/logs" "$WD/data"
source "$WD/.venv/bin/activate"
export PHYLO_MODELS="$WD/models" DEVICE=mps THREADS=8 PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_DISABLE_TELEMETRY=1
cd "$HERE"
echo "== download"; python mac_download.py "$WD/models"
echo "== probes + windows"
[ -f "$WD/data/probe_wikitext.txt" ] || python mac_probes.py "$WD/data"
export HF_HUB_OFFLINE=1
[ -f "$WD/cache/windows.pt" ] || PROBE_TS="$WD/data/probe.txt" PROBE_WK="$WD/data/probe_wikitext.txt" python make_windows.py "$WD/cache/windows.pt"
echo "== trace"; python trace.py "$WD/cache/windows.pt" "$WD/cache"
BIG="gpt2-large gpt2-xl pythia-1.4b Qwen2.5-1.5B"
echo "== calibration pairs (also crossed on the cloud CPU)"
DONORS=gpt2,Qwen2.5-0.5B python cross_matrix.py "$WD/cache/windows.pt" "$WD/cache" "$WD/pairs" pythia-1b SmolLM2-360M
echo "== big recipients, every donor"
python cross_matrix.py "$WD/cache/windows.pt" "$WD/cache" "$WD/pairs" $BIG
echo "== every recipient, big donors"
DONORS=$(echo $BIG | tr ' ' ',') python cross_matrix.py "$WD/cache/windows.pt" "$WD/cache" "$WD/pairs"
echo "== first-token fix (protocol v2)"
ALL=$(python -c "from models import PANEL; print(' '.join(PANEL))")
python firsttoken_fix.py "$WD/cache/windows.pt" "$WD/cache" "$WD/pairs" "$WD/firsttoken.json" $ALL
echo "== similarity"; python similarity.py "$WD/cache" "$WD/similarity.json"
python summarize.py "$WD/pairs" "$WD/firsttoken.json" "$WD/similarity.json" > "$WD/digest.txt"
echo DONE
