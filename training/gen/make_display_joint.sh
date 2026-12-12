#!/usr/bin/env bash
# Display data for the joint detector and recognizer runs, in resumable pieces (every stage skips what is already written):
#   gen/make_display_joint.sh MODE [OUT]            OUT defaults to $ONEOCR_HOME/data/display
#   scenes   device scenes for the detector, plus their engine-style 32 px line crops (train and val, different seeds)
#   lines    plain display lines at the model height: kinds train / dp / ep, train and validation seeds
#   library  small device pictures for the document pages (train and val)
#   pages    mixed document pages with device photos in figures, invoices and receipts (needs the library, Chromium, fonts and texts)
#   cut      the held-out synthetic dev and tune sets, with SHA256SUMS
# Sizes are set by N_* variables below. Label provenance: the generators' own inputs; no model, OCR or licensed segment font is involved.
set -euo pipefail
mode=$1
home=${ONEOCR_HOME:-$HOME/oneocr}
out=$(realpath -m "${2:-$home/data/display}")
jobs=${JOBS:-8}
cd "$(dirname "$0")/.."
N_SCENES=${N_SCENES:-30000} N_SCENES_VAL=${N_SCENES_VAL:-1000}
N_LINES_TRAIN=${N_LINES_TRAIN:-400000} N_LINES_DP=${N_LINES_DP:-200000} N_LINES_EP=${N_LINES_EP:-200000} N_LINES_VAL=${N_LINES_VAL:-6000}
N_LIBRARY=${N_LIBRARY:-4000} N_LIBRARY_VAL=${N_LIBRARY_VAL:-300}
N_PAGES=${N_PAGES:-8000} N_PAGES_VAL=${N_PAGES_VAL:-400}
case $mode in
  scenes)
    uv run python -m gen.seg7_joint scenes --split train --n "$N_SCENES" --seed 20269001 --out "$out/scenes/train" --jobs "$jobs"
    uv run python -m gen.seg7_joint scenes --split train --n "$N_SCENES_VAL" --seed 20269777 --out "$out/scenes/val" --jobs "$jobs"
    ;;
  lines)
    for k in "train $N_LINES_TRAIN" "dp $N_LINES_DP" "ep $N_LINES_EP"; do
      set -- $k
      uv run python -m gen.seg7_joint lines --kind "$1" --n "$2" --seed 20269101 --out "$out/lines" --jobs "$jobs"
      uv run python -m gen.seg7_joint lines --kind "$1" --n "$N_LINES_VAL" --seed 20269888 --out "$out/lines_val" --jobs "$jobs" --shard 6000
    done
    ;;
  library)
    uv run python -m gen.seg7_joint scenes --split train --n "$N_LIBRARY" --seed 20269301 --size 480x360 --no-lines --out "$out/library/train" --jobs "$jobs"
    uv run python -m gen.seg7_joint scenes --split train --n "$N_LIBRARY_VAL" --seed 20269999 --size 480x360 --no-lines --out "$out/library/val" --jobs "$jobs"
    ;;
  pages)
    # train pages use the train library, validation pages the validation library, so no picture appears in both.
    # Chunks of 500 pages append to the manifest, so a stopped run resumes where its manifest ends.
    pg="$out/pages-devices"
    for part in "train $N_PAGES $out/library/train" "val $N_PAGES_VAL $out/library/val"; do
      set -- $part
      export ONEOCR_DEVICE_LIBRARY="$3"
      done_n=0; [ -f "$pg/$1/manifest.jsonl" ] && done_n=$(wc -l < "$pg/$1/manifest.jsonl")
      while [ "$done_n" -lt "$2" ]; do
        c=$(( $2 - done_n < 500 ? $2 - done_n : 500 ))
        uv run python -m pages --config configs/pages-devices.yaml --n "$c" --start "$done_n" --seed 20269401 --split "$1" --out "$pg" --workers "$jobs"
        done_n=$(( done_n + c ))
      done
    done
    uv run python -m pages.check "$pg" --split train --n 300 --workers "$jobs" --report "$pg/check-train.json" > /dev/null || true
    uv run python -m pages.check "$pg" --split val --n 200 --workers "$jobs" --report "$pg/check-val.json" > /dev/null || true
    ;;
  cut)
    dev=${DEV_OUT:-$home/dev}
    uv run python -m gen.seg7_joint cut --split dev --per 30 --seed 20269501 --out "$dev/seg7-dev-v2" --jobs "$jobs"
    uv run python -m gen.seg7_joint cut --split tune --per 20 --seed 20269601 --out "$dev/seg7-tune-v2" --jobs "$jobs"
    for d in seg7-dev-v2 seg7-tune-v2; do (cd "$dev/$d" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS); done
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
