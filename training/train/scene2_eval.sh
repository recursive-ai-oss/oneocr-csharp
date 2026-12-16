#!/bin/sh
# Out-of-fold table of the finders and refiners continued on generated in-scene pictures, and the reporter photographs with the all-fold models.
#   . gen/joint_env.sh && sh train/scene2_eval.sh OUTDIR [REPORTER_DIR]
# Reads the 4 fold finders (dbnet-poolai-f*), the 4 fold refiners (dbnet-refinew3-f*) and the all-fold pair; the pool, the held-out document
# pages and the display recognizers' folds are the ones of the earlier out-of-fold runs.
set -e
O=${1:?out dir}; REP=${2:-}
U=$ONEOCR_HOME/u199; R=$ONEOCR_HOME/runs; mkdir -p "$O"
FM=""; FR=""; SR=""
for F in 0 1 2 3; do
  FM="$FM $F=$R/dbnet-poolai-f$F/final.pt"; FR="$FR $F=$R/dbnet-refinew3-f$F/final.pt"; SR="$SR $F=$R/seg7-v3-$F/final.pt"
done
DOCS=$(grep -o -- '--docs [^ ]*' "$U/win-eval-args.txt" | tr '\n' ' ')
# shellcheck disable=SC2086
uv run python -m eval.display_pool_oof --pool "$U/pool8/all" --thr 0.3 --fold-model $FM --fold-refiner $FR --expand 0.6 $DOCS \
  --out "$O/oof.json" --dump "$O/oof.dump.json" > "$O/oof.log" 2>&1
REPARGS=""
if [ -n "$REP" ]; then
  REPARGS="--reporter $REP --reporter-finder $R/dbnet-poolai-fall/final.pt@512 --reporter-refiner all=$R/dbnet-refinew3-fall/final.pt --reporter-recognizer all=$R/seg7-v3-all/final.pt --thr 0.3 --expand 0.6"
fi
# shellcheck disable=SC2086
uv run python -m eval.display_pool_read_folds --pool "$U/pool8/all" --dump "$O/oof.dump.json" --fold-recognizer $SR \
  --reference all=$R/seg7-v3-all/final.pt --out "$O/read.json" $REPARGS > "$O/read.log" 2>&1
echo eval-done
