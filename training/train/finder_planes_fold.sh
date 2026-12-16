#!/bin/sh
# One fold of the window finder with input planes (configs/dbnet-pf-<variant>.yaml): pl = contrast/top-hat/black-hat/edge planes, heat = the
# frozen 0.3.0 detector's text map, all = both. Same data, steps and seed as the plain fold finders (configs/dbnet-poolfold.yaml).
#   . gen/joint_env.sh && sh train/finder_planes_fold.sh VARIANT FOLD POOL BASE WORK [UNTIL]      FOLD -1 = every fold
# The fold's pictures are built once under WORK and shared by the variants. Resumable: a finished run (final.pt) is skipped.
set -e
V=${1:?variant}; F=${2:?fold}; POOL=${3:?pool}; BASE=${4:?base}; WORK=${5:?work}; UNTIL=${6:-}
NAME=f$F; [ "$F" = "-1" ] && NAME=fall
export ONEOCR_FOLD=$NAME ONEOCR_FOLD_WIN=$WORK/finder-$NAME
[ -e "$ONEOCR_HOME/runs/dbnet-pf-$V-$NAME/final.pt" ] && exit 0
if [ ! -e "$ONEOCR_FOLD_WIN/fold.json" ]; then
  uv run python -m gen.display_pool_folds fold --pool "$POOL" --base "$BASE" --fold "$F" --out "$ONEOCR_FOLD_WIN"
fi
if [ -n "$UNTIL" ]; then uv run python -m train.detect configs/dbnet-pf-$V.yaml --until "$UNTIL"; else uv run python -m train.detect configs/dbnet-pf-$V.yaml; fi
