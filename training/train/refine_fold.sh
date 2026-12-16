#!/bin/sh
# One display-refiner fold: build its training pictures (unless they exist), train, then drop the pictures to save disk.
#   . gen/joint_env.sh && sh train/refine_fold.sh FOLD POOL BASE WORK     (FOLD -1 = every fold, the candidate)
# POOL: `gen.display_pool_folds pool` output; BASE: the window finder's base pictures (gen/make_display_windows.sh);
# WORK: directory for the fold's pictures and the base-picture hash cache. Resumes from the run's latest checkpoint.
set -e
F=${1:?fold}; POOL=${2:?pool}; BASE=${3:?base}; WORK=${4:?work dir}
NAME=f$F; [ "$F" = "-1" ] && NAME=fall
export ONEOCR_FOLD_REF=$WORK/$NAME ONEOCR_FOLD_RUN=dbnet-refinefold-$NAME
[ -e "$ONEOCR_HOME/runs/$ONEOCR_FOLD_RUN/final.pt" ] && exit 0  # already trained
if [ ! -e "$ONEOCR_FOLD_REF/fold.json" ]; then
  uv run python -m gen.display_refiner_folds fold --pool "$POOL" --base "$BASE" --fold "$F" --out "$ONEOCR_FOLD_REF" --cache "$WORK/base-dhash.json"
fi
uv run python -m train.detect configs/dbnet-refinefold.yaml
if [ -e "$ONEOCR_HOME/runs/$ONEOCR_FOLD_RUN/final.pt" ] && [ "${KEEP_PICTURES:-0}" != "1" ]; then
  rm -rf "$ONEOCR_FOLD_REF"
fi
