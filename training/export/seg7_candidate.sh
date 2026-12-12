#!/usr/bin/env bash
# Calibrates and exports a display-recognizer checkpoint as a model container with parity fixtures.
#   export/seg7_candidate.sh CHECKPOINT VERSION OUT_DIR WORK_DIR [EXTRA_CALIB_SETS]
# The `calibration` curves are fitted on the calibration split (the base calibration lines plus the first 700 lines of each extra calibration
# set that exists: decimal-point and big-readout lines), ECE is reported on the validation and held-out sets. Needs ONEOCR_HOME.
set -euo pipefail
cd "$(dirname "$0")/.."
ck=$1 ver=$2 out=$3 work=$4 extra=${5:-"dp_calib ep_calib"}
D=$ONEOCR_HOME/data/seg7
mkdir -p "$out" "$work/calib/images" "$work/devparent"
: >"$work/calib/labels.jsonl"
for d in calib $extra; do
  [ -d "$D/$d" ] || continue
  n=100000
  [ "$d" = calib ] || n=700
  head -n $n "$D/$d/labels.jsonl" >>"$work/calib/labels.jsonl"
  for id in $(python3 -c "import json,sys; print(' '.join(json.loads(l)['id'] for l in open('$D/$d/labels.jsonl').readlines()[:$n]))"); do
    ln -sf "$D/$d/images/$id.png" "$work/calib/images/$id.png"
  done
done
ln -sfn "$D/devlines" "$work/devparent/seg7"
DEVS=()
for d in val devlines dp_val dp_held ep_val ep_held; do [ -d "$D/$d" ] && DEVS+=(--dev "$d=$D/$d"); done
uv run python -m eval.seg7_calibrate --checkpoint "$ck" --calib "$work/calib" "${DEVS[@]}" --out "$out/calibration.json" --report "$out/calib-report.json" >/dev/null
uv run python -m export.family --checkpoint "$ck" --family seg7 --calibration "$out/calibration.json" --out "$out/seg7-v1-$ver.onm" --version "$ver" --name seg7-v1 \
  --dev "$work/devparent" --report "$out/export-report.json" >/dev/null
uv run python -m parity.fixtures --model "$out/seg7-v1-$ver.onm" --data "$D/devlines" --out "$out/parity" --n 24 --max-width 640 >/dev/null
sha256sum "$out/seg7-v1-$ver.onm" | tee "$out/SHA256SUMS"
