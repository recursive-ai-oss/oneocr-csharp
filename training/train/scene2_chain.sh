#!/bin/sh
# Resumable chain: for every fold, the finder and then the refiner continued on generated in-scene pictures.
#   sh train/scene2_chain.sh KIND... (default: finder refiner)   run from training/ on the worker
set -e
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/oneocr/uv-cache}
. gen/joint_env.sh
U=$ONEOCR_HOME/u199
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader; uptime
for F in ${FOLDS:-0 1 2 3 -1}; do
  for K in ${@:-finder refiner}; do
    echo "== $K fold $F $(date)"
    sh train/scene2_fold.sh "$K" "$F" "$U/pool8/all" "$U/win" "$U/ref" "$U/scene/main/scenes"
  done
done
echo chain-done
