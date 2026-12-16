#!/usr/bin/env bash
# Trains the fold display recognizers (and the all-photographs candidate) one after the other; resumable: a finished run (final.pt) is skipped and an
# unfinished one continues from its latest checkpoint, so a lease that ends mid-run loses nothing.
#   train/display_folds.sh [FOLD ...]        folds default to 0 1 2 3 all; needs ONEOCR_HOME, FOLDDATA (output of gen.display_fold_lines) and DISPLAY_POOL_LINES
set -euo pipefail
cd "$(dirname "$0")/.."
export ONEOCR_HOME=${ONEOCR_HOME:-$HOME/oneocr}
export FOLDDATA=${FOLDDATA:?output of gen.display_fold_lines}
export DISPLAY_POOL_LINES=${DISPLAY_POOL_LINES:?AI-photo and meter-crop line sets}
for f in ${@:-0 1 2 3 all}; do
  export ONEOCR_FOLD=$f
  if [ -e "$ONEOCR_HOME/runs/seg7-v3-$f/final.pt" ]; then echo "fold $f done"; continue; fi
  nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader; uptime
  uv run python -m train.display configs/seg7-v3-fold.yaml
done
