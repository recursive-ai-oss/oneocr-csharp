#!/bin/sh
# One fold of the scene-surround window finder: build the fold's pictures, add the real-surround copies, continue the fold's own finder.
#   . gen/joint_env.sh && sh train/finder_scene_fold.sh FOLD POOL BASE WORK      (FOLD -1 = every fold)
set -e
F=${1:?fold}; POOL=${2:?pool}; BASE=${3:?base}; WORK=${4:?work dir}
NAME=f$F; [ "$F" = "-1" ] && NAME=fall
export ONEOCR_FOLD_WIN=$WORK/s$NAME ONEOCR_FOLD_RUN=dbnet-poolscene-$NAME ONEOCR_FOLD_INIT=$ONEOCR_HOME/runs/dbnet-poolfold-$NAME/final.pt
[ -e "$ONEOCR_HOME/runs/$ONEOCR_FOLD_RUN/final.pt" ] && exit 0
W=$ONEOCR_FOLD_WIN
if [ ! -e "$W/fold.json" ]; then
  uv run python -m gen.display_pool_folds fold --pool "$POOL" --base "$BASE" --fold "$F" --out "$W"
fi
for D in pool eye real; do
  [ -e "$W/$D-bgfar" ] || uv run python -m gen.display_far_scenes --src "$W/$D" --out "$W/$D-bgfar" --bg-src "$W/real:$W/ai" --scale-min 0.15 --scale-max 0.5 --seed 2301
done
uv run python -m train.detect configs/dbnet-poolscene.yaml
if [ -e "$ONEOCR_HOME/runs/$ONEOCR_FOLD_RUN/final.pt" ] && [ "${KEEP_PICTURES:-0}" != "1" ]; then
  rm -rf "$W"
fi
