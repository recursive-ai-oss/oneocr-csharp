#!/usr/bin/env bash
# Candidates of the joint detector run: blends of the selected checkpoint with its parent exported as containers (with parity fixtures), and the
# tables that go with them (validation-page guards, display recall on synthetic panels and on the real device photos).
#   train/joint_detector_candidates.sh RUN_DIR OUT_DIR VERSION
# Needs the environment of gen/joint_env.sh (ONEOCR_DET_BASE is the parent checkpoint) and the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
run=$1 out=$2 version=$3
home=${ONEOCR_HOME:-$HOME/oneocr}
mkdir -p "$out"
bash train/receipt_candidates.sh "$ONEOCR_DET_BASE" "$run/best.pt" "$run/run_manifest.json" "$out" "$version" 0.5 0.75 1.0
sets=(--set dev="$home/dev/seg7-dev-v2" --set tune="$home/dev/seg7-tune-v2" --set real="$home/eval/seg7-real-eval-v2")
ck=(--checkpoint base="$ONEOCR_DET_BASE" --checkpoint best="$run/best.pt" --checkpoint final="$run/final.pt"
    --checkpoint a0.5="$out/ft-a0.5.pt" --checkpoint a0.75="$out/ft-a0.75.pt")
uv run python -m eval.det_guard configs/dbnet-joint.yaml "${ck[@]}" --out "$out/guard.json"
uv run python -m eval.det_display_recall "${sets[@]}" "${ck[@]}" --out "$out/display_recall.json"
for a in 0.5 0.75 1.0; do
  uv run python -m parity.dbnet_fixtures --model "$out/det-a$a.onm" --pages "$ONEOCR_PAGES/val/images" --out "$out/parity-a$a"
  uv run python -m parity.dbnet_postprocess --fixtures "$out/parity-a$a" --model "$out/det-a$a.onm"
done
