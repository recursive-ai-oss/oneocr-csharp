#!/usr/bin/env bash
# The replay data of the joint recognizer and detector runs, regenerated from the committed scripts. Every piece writes under $ONEOCR_HOME/data/replay:
#   gen/make_replay_joint.sh MODE
#   lines     configs/lines-joint.yaml: main stream, replay packs, validation sets (CPU render, then the validation sets degraded once on the GPU)
#   web       real public-domain web pages in Chromium: line crops (web-lines/) and detector windows (web-windows/); pages drift over time, so the
#             page hashes of this run are in its pages.jsonl
#   cord      CORD v2 train/calib/val word crops
#   phone     phone-style validation word crops from a page set with word-box truth (PHONE_PAGES, PHONE_TRUTH)
#   receipts  engine line crops of the generated receipt photos: the page reader (RECEIPT_ENGINE_DIR holds the model, detector, character model
#             and word frequencies) is run over the photos, then the crops are cut where it cuts them
# Needs ONEOCR_FONT_ROOT, ONEOCR_TEXT_ROOT, PLAYWRIGHT_BROWSERS_PATH, dotnet and uv on PATH.
set -euo pipefail
mode=$1
home=${ONEOCR_HOME:-$HOME/oneocr}
out=$home/data/replay
cd "$(dirname "$0")/.."
case $mode in
  lines) CFG=configs/lines-joint.yaml bash gen/make_lines_r1.sh "$out/lines-joint" ;;
  web) uv run python -m gen.web_lines render --config configs/web-lines-v1.yaml --out "$out/web-lines" --windows-dir "$out/web-windows" --workers "${WORKERS:-6}" ;;
  cord) bash gen/make_cord_lines.sh "$out/cord-lines" ;;
  phone) bash gen/make_phone_lines.sh "phone-v4=${PHONE_PAGES:?}:${PHONE_TRUTH:?}" -- "$out/phone-lines" ;;
  receipts)
    src=$home/data/gen-receipts/src
    w=${RECEIPT_ENGINE_DIR:-$home/data/gen-receipts/engine-weights}
    bash gen/receipt_engine_run.sh "$w/crnn-v0-0.7.3.onm" "$w/dbnet-lite-v1-0.3.2.onm" "$w/charlm-v1.bin" "$w/wordfreq-v2.bin" "$src/images" "$out/gen-receipts/engine" 8
    bash gen/make_receipt_lines.sh "$src/images" "$src/labels" "$out/gen-receipts/engine" "$out/gen-receipts"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
