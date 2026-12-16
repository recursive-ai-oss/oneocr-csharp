#!/usr/bin/env bash
# Candidates of the joint recognizer run: the selected checkpoint and its blends with the starting weights, each calibrated, exported as a container
# (v1, decision curve and reporting curve), checked on the fp16-rounded weights, with parity fixtures, and one table of line CER per set.
#   train/joint_recognizer_candidates.sh CKPT OUT_DIR VERSION [W ...]       (W: share of CKPT in the blend; default 0.5 0.7 0.85 1.0)
# Needs gen/joint_env.sh, the calibration sets (configs/lines-joint-calib.yaml, display lines of gen.seg7_joint) under CALIB_DIR, the eval crops under CROPS.
set -euo pipefail
cd "$(dirname "$0")/.."
ck=$1 out=$2 version=$3
shift 3
ws=${*:-0.5 0.7 0.85 1.0}
home=${ONEOCR_HOME:-$HOME/oneocr}
calib=${CALIB_DIR:-$home/data/calib-joint} crops=${CROPS:-$home/eval-crops}
mkdir -p "$out"
models=() cfg=configs/crnn-joint.yaml tabm=(--model "base=$ONEOCR_START")
for w in $ws; do
  if [ "$w" = 1.0 ]; then cp "$ck" "$out/w$w.pt"; else uv run python -m export.blend_checkpoints "$ONEOCR_START" "$ck" "$out/w$w.pt" --alpha "$w"; fi
  models+=(--model "w$w=$out/w$w.pt")
done
uv run python -m eval.joint_calibrate $cfg --calib-dir "$calib" "${models[@]}" --crops real=$crops/real --crops dev2=$crops/dev-v2 --crops tune2=$crops/tune-v2 --out "$out/calibration"
for w in $ws; do
  d=$out/w$w
  mkdir -p "$d"
  uv run python -m export.export --checkpoint "$out/w$w.pt" --out "$d/crnn-v0.v0.onm" --version "$version-w$w" > /dev/null
  uv run python -m export.export --checkpoint "$out/w$w.pt" --out "$d/crnn-v0.pre.onm" --version "$version-w$w" --format-version 1 --calibration "$out/calibration/w$w/calibration.json" > "$d/export.json"
  uv run python -m export.add_report_calibration "$d/crnn-v0.pre.onm" "$d/crnn-v0-$version-w$w.onm" --from-json "$out/calibration/w$w/calibration.json" --version "$version-w$w"
  rm "$d/crnn-v0.pre.onm"
  uv run python -m parity.fixtures --model "$d/crnn-v0.v0.onm" --model-v1 "$d/crnn-v0-$version-w$w.onm" --data "$ONEOCR_JOINT/val" --out "$d/parity" --n 40 > /dev/null
  sha256sum "$d/crnn-v0-$version-w$w.onm" | tee -a "$out/SHA256SUMS"
  tabm+=(--model "w$w=$out/w$w.pt" --model "w$w-fp16=$d/crnn-v0-$version-w$w.onm")
done
uv run python -m eval.joint_table $cfg "${tabm[@]}" --crops real=$crops/real --crops dev2=$crops/dev-v2 --crops tune2=$crops/tune-v2 --out "$out/table.json" > "$out/table.md"
uv run python -m eval.joint_table --latency "${tabm[@]:0:2}" "${tabm[@]:2:2}" > "$out/latency.json" || true
uv run python -m eval.joint_pass "$out/table.json" --base base | tee "$out/pass.txt"
