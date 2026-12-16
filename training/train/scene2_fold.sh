#!/bin/sh
# One fold of the window finder or the refiner continued on generated in-scene device pictures (configs/dbnet-poolai.yaml, dbnet-refinew3.yaml).
#   . gen/joint_env.sh && sh train/scene2_fold.sh KIND FOLD POOL BASE WORK SCENES      KIND = finder | refiner, FOLD -1 = every fold
# SCENES is the scene-layout directory label/scene_chain.py assembled. Resumable: a finished run (final.pt) is skipped.
set -e
K=${1:?finder|refiner}; F=${2:?fold}; POOL=${3:?pool}; BASE=${4:?base}; WORK=${5:?work dir}; SCENES=${6:?scene dir}
NAME=f$F; [ "$F" = "-1" ] && NAME=fall
if [ "$K" = "finder" ]; then
  export ONEOCR_FOLD_WIN=$WORK/ai-finder-$NAME ONEOCR_FOLD_RUN=dbnet-poolai-$NAME ONEOCR_FOLD_INIT=$ONEOCR_HOME/runs/dbnet-poolfold-$NAME/final.pt
  CFG=configs/dbnet-poolai.yaml; DIR=$ONEOCR_FOLD_WIN
else
  export ONEOCR_FOLD_REF=$WORK/ai-refiner-$NAME ONEOCR_FOLD_RUN=dbnet-refinew3-$NAME ONEOCR_FOLD_INIT=$ONEOCR_HOME/runs/dbnet-refinew2-$NAME/final.pt
  CFG=configs/dbnet-refinew3.yaml; DIR=$ONEOCR_FOLD_REF
fi
[ -e "$ONEOCR_HOME/runs/$ONEOCR_FOLD_RUN/final.pt" ] && exit 0
if [ ! -e "$DIR/fold.json" ]; then
  if [ "$K" = "finder" ]; then
    uv run python -m gen.display_pool_folds fold --pool "$POOL" --base "$BASE" --fold "$F" --out "$DIR" --ai-scene "$SCENES"
  else
    uv run python -m gen.display_refiner_folds fold --pool "$POOL" --base "$BASE" --fold "$F" --out "$DIR" --cache "$WORK/base-dhash.json" \
      --wide-p 0.5 --wide-max 3.0 --scene-copies 12 --scene-cap 3000 --panels 3000 --ai-scene "$SCENES" --ai-copies 6
  fi
fi
uv run python -m train.detect "$CFG"
if [ -e "$ONEOCR_HOME/runs/$ONEOCR_FOLD_RUN/final.pt" ] && [ "${KEEP_PICTURES:-0}" != "1" ]; then
  rm -rf "$DIR"
fi
