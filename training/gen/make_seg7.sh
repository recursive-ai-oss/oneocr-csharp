#!/usr/bin/env bash
# Seven-segment display data on the worker. ONEOCR_HOME holds the output (data/seg7), ONEOCR_FONT_ROOT the pinned label fonts.
# Seeds are fixed here; every set is reproduced by the same command. Train, validation, calibration, dev and sealed use disjoint seeds, and dev and
# sealed also draw their styles and words from their own pockets (gen/seg7_render.py POCKETS, gen/seg7.py word lists).
set -euo pipefail
OUT="${ONEOCR_HOME:?}/data/seg7"
JOBS="${JOBS:-16}"
cd "$(dirname "$0")/.."
run() { uv run python -m gen.seg7 "$@"; }
case "${1:-all}" in
  train)  run lines --split train --n "${N:-300000}" --seed 20268001 --out "$OUT" --name seg7_train --jobs "$JOBS" --shard 30000 ;;
  val)    run png --split train --n 3000 --seed 20268002 --out "$OUT/val" --jobs "$JOBS" ;;
  calib)  run png --split train --n 6000 --seed 20268003 --out "$OUT/calib" --jobs "$JOBS" ;;
  devlines) run png --split dev --n 3000 --seed 20268004 --out "$OUT/devlines" --jobs "$JOBS" ;;
  dev)    run panels --split dev --seed 20268101 --out "${ONEOCR_HOME}/dev/seg7-dev-v1" --counts lcd-clean=30,led-clean=30,lcd-photo=40,led-photo=40 ;;
  sealed) run panels --split sealed --seed 20268201 --out "${ONEOCR_HOME}/eval/seg7-sealed-v1" --counts lcd-clean=10,led-clean=10,lcd-photo=15,led-photo=15 ;;
esac
