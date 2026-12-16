#!/bin/sh
# Out-of-fold table for finders of some folds only: windows (coverage, false windows, document pages) with the fold refiners, then the fold
# display recognizers read the refiner lines (values exact, line CER).
#   . gen/joint_env.sh && sh train/finder_planes_eval.sh OUTDIR "F=FINDER_CKPT ..." "F=REFINER_CKPT ..." "F=RECOGNIZER_CKPT ..." "FOLD..." [extra oof args]
set -e
O=${1:?out}; FM=${2:?finders}; FR=${3:?refiners}; SR=${4:?recognizers}; FOLDS=${5:?folds}; shift 5; mkdir -p "$O"
U=$ONEOCR_HOME/u199
DOCS=$(grep -o -- '--docs [^ ]*' "$U/win-eval-args.txt" | tr '\n' ' ')
# shellcheck disable=SC2086
uv run python -m eval.display_pool_oof --pool "$U/pool8/all" --thr 0.3 --fold-model $FM --fold-refiner $FR --expand 0.6 $DOCS --only-folds $FOLDS \
  --out "$O/oof.json" --dump "$O/oof.dump.json" "$@" > "$O/oof.log" 2>&1
# shellcheck disable=SC2086
uv run python -m eval.display_pool_read_folds --pool "$U/pool8/all" --dump "$O/oof.dump.json" --fold-recognizer $SR \
  --reference all=$ONEOCR_HOME/runs/seg7-v3-all/final.pt --out "$O/read.json" > "$O/read.log" 2>&1
echo eval-done
