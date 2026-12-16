#!/bin/sh
# Reads the finder lines of an out-of-fold run with fold recognizers, without and with the tile re-read (tau 0.95), for eval.display_pool_cmp.
#   . gen/joint_env.sh && sh train/display_rec.sh OUTDIR "F=RECOGNIZER_CKPT ..." FINDER_OUTDIR
# FINDER_OUTDIR holds base/oof.dump.json and tiles/oof.dump.json (train/finder_planes_eval.sh, the second with --refiner-tiles 600).
set -e
O=${1:?out}; SR=${2:?recognizers}; S=${3:?finder out}; mkdir -p "$O"
P=$ONEOCR_HOME/u199/pool8/all; R=$ONEOCR_HOME/runs
uv run python -m eval.display_pool_read_folds --pool "$P" --dump "$S/base/oof.dump.json" --fold-recognizer $SR --reference all="$R/seg7-v3-all/final.pt" --out "$O/base.read.json" > "$O/base.log" 2>&1
uv run python -m eval.display_pool_tilefilter --pool "$P" --base-dump "$S/base/oof.dump.json" --tile-dump "$S/tiles/oof.dump.json" --fold-recognizer $SR --tau 0.95 --write-tau 0.95 --write "$O/tf.dump.json" --out "$O/tf.json" > "$O/tf.log" 2>&1
uv run python -m eval.display_pool_read_folds --pool "$P" --dump "$O/tf.dump.json" --fold-recognizer $SR --reference all="$R/seg7-v3-all/final.pt" --out "$O/tf.read.json" > "$O/tf.read.log" 2>&1
