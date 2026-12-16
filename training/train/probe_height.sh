#!/usr/bin/env bash
# Recognizer input-height probe: the joint recipe at 32 and at 48 px, same seed and schedule, then one table of line CER per validation set.
#   bash train/probe_height.sh [STEPS]      (GPU; resumable: run it again after a lease ends)
set -euo pipefail
cd "$(dirname "$0")/.."
steps=${1:-6000}
export PATH=$HOME/.local/bin:$HOME/dotnet10:$PATH DOTNET_ROOT=$HOME/dotnet10
export ONEOCR_HOME=${ONEOCR_HOME:-$HOME/oneocr}
: "${ONEOCR_FONT_ROOT:?}" "${ONEOCR_TEXT_ROOT:?}"  # set by the caller, as for the other generators
. gen/joint_env.sh
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv; uptime; df -h "$ONEOCR_HOME" | tail -1
out=$ONEOCR_HOME/runs/probe-height
mkdir -p "$out"
# validation line sets of the replay mix are rendered clean on the CPU and degraded once on the GPU
[ -f "$ONEOCR_JOINT/shot_val/labels.jsonl" ] || STAGE=materialize bash gen/make_replay_joint.sh lines
crops=$ONEOCR_HOME/eval-crops
if [ ! -f "$crops/real/labels.jsonl" ]; then
  uv run python -m eval.seg7_crops --set "$ONEOCR_HOME/eval/seg7-real-eval-v2" --out "$crops/real"
  uv run python -m eval.seg7_crops --set "$ONEOCR_HOME/dev/seg7-dev-v2" --out "$crops/dev-v2"
  uv run python -m eval.seg7_crops --set "$ONEOCR_HOME/dev/seg7-tune-v2" --out "$crops/tune-v2"
fi
for h in 32 48; do
  cfg=configs/crnn-joint.yaml; [ $h = 48 ] && cfg=configs/crnn-joint-h48.yaml
  uv run python -m train.run $cfg --steps "$steps" --run-dir "$out/h$h" 2>&1 | grep -v '^{"step": [0-9]*, "val"' | tail -n 400 >> "$out/h$h.log" || true
done
