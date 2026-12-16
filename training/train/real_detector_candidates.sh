#!/usr/bin/env bash
# Candidates of the real-photo detector run: blends of the selected checkpoint with the document detector it descends from, exported as containers
# with parity fixtures, and the tables that go with them (validation-page guards, display recall on the synthetic dev and tune cuts and on the
# held-out real development sets; the evaluation photographs are reported as information only).
#   train/real_detector_candidates.sh RUN_DIR OUT_DIR VERSION
# Environment: gen/joint_env.sh (ONEOCR_DET_BASE is the parent to blend with), ONEOCR_REAL_POOL, and optionally
#   REAL_DEV   a held-out real development set (truth/ and images/ or pages/ below it); the pool's own held-out slice is always used
set -euo pipefail
cd "$(dirname "$0")/.."
run=$1 out=$2 version=$3
home=${ONEOCR_HOME:-$HOME/oneocr}
mkdir -p "$out"
bash train/receipt_candidates.sh "$ONEOCR_DET_BASE" "$run/best.pt" "$run/run_manifest.json" "$out" "$version" 0.5 0.75 1.0
sets=(--set dev="$home/dev/seg7-dev-v2" --set tune="$home/dev/seg7-tune-v2" --set real-held-out="${ONEOCR_REAL_HELD_OUT:-$home/u199/pool-real/yandex/dev}"
      --set eval-info="$home/eval/seg7-real-eval-v2")
[ -n "${REAL_DEV:-}" ] && sets+=(--set real-dev="$REAL_DEV")
ck=(--checkpoint base="$ONEOCR_DET_BASE" --checkpoint joint="$ONEOCR_DET_JOINT" --checkpoint best="$run/best.pt" --checkpoint final="$run/final.pt"
    --checkpoint a0.5="$out/ft-a0.5.pt" --checkpoint a0.75="$out/ft-a0.75.pt" --checkpoint a1.0="$out/ft-a1.0.pt")
for s in "$run"/snap-*.pt; do [ -e "$s" ] && ck+=(--checkpoint "$(basename "$s" .pt)=$s"); done
uv run python -m eval.det_guard configs/dbnet-real.yaml "${ck[@]}" --out "$out/guard.json"
uv run python -m eval.det_display_recall "${sets[@]}" "${ck[@]}" --out "$out/display_recall.json"
for a in 0.5 0.75 1.0; do
  uv run python -m parity.dbnet_fixtures --model "$out/det-a$a.onm" --pages "$ONEOCR_PAGES/val/images" --out "$out/parity-a$a"
  uv run python -m parity.dbnet_postprocess --fixtures "$out/parity-a$a" --model "$out/det-a$a.onm"
done
