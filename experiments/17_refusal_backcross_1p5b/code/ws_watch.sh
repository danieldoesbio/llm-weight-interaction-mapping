#!/bin/bash
# Stops the backcross run at the first WindowServer display-stuck line (parent script first, then sampler).
cd ~/model-gwas-phylogeny/rf || exit 1
echo "WS_WATCH START $(date)"
log stream --style compact --predicate 'process == "WindowServer"' 2>/dev/null | while read -r line; do
  if echo "$line" | grep -qiE "has become stuck|all displays are stuck"; then
    echo "DISPLAY STUCK $(date): $line"
    pkill -f code/mac_BC.sh; sleep 1; pkill -f code/rfgen.py; pkill -f code/judge_clf.py
    echo "RUN STOPPED BY WS_WATCH $(date)"; exit 0
  fi
done
