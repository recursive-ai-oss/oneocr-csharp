#!/bin/sh
# One fold of the wide-window display refiner (configs/dbnet-refinew.yaml): like refine_fold.sh, with wide windows and in-scene copies.
#   . gen/joint_env.sh && sh train/refinew_fold.sh FOLD POOL BASE WORK     (FOLD -1 = every fold)
set -e
F=${1:?fold}; POOL=${2:?pool}; BASE=${3:?base}; WORK=${4:?work dir}
NAME=f$F; [ "$F" = "-1" ] && NAME=fall
V=${VARIANT:-w}   # w: wide windows; w2: also panels
export ONEOCR_FOLD_REF=$WORK/$V$NAME ONEOCR_FOLD_RUN=dbnet-refine$V-$NAME
PAN=0; CFG=configs/dbnet-refinew.yaml; [ "$V" = "w2" ] && PAN=3000 && CFG=configs/dbnet-refinew2.yaml
[ -e "$ONEOCR_HOME/runs/$ONEOCR_FOLD_RUN/final.pt" ] && exit 0
if [ ! -e "$ONEOCR_FOLD_REF/fold.json" ]; then
  uv run python -m gen.display_refiner_folds fold --pool "$POOL" --base "$BASE" --fold "$F" --out "$ONEOCR_FOLD_REF" --cache "$WORK/base-dhash.json" \
    --wide-p 0.5 --wide-max 3.0 --scene-copies 12 --scene-cap 3000 --panels $PAN
fi
uv run python -m train.detect $CFG
if [ -e "$ONEOCR_HOME/runs/$ONEOCR_FOLD_RUN/final.pt" ] && [ "${KEEP_PICTURES:-0}" != "1" ]; then
  rm -rf "$ONEOCR_FOLD_REF"
fi
