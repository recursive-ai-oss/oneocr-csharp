#!/usr/bin/env bash
# The multi-script dev table in one command: reads the pages of every evaluation set (or --sets), scores them with ms_score.py and prints
# the table beside the Tesseract best rows.
#
#   bench/scripts/ms_table.sh --root DEV_DIR --out RUN_DIR [--models DIR | --families FILE,FILE] [--sets ms-ja,ms-ko] [--hint] \
#                             [--languages ar,he] [--degree N] [--resume]
#
# Run it in chunks of a few sets (--sets) with --resume; the table at the end covers whatever is in RUN_DIR. Needs the .NET 10 SDK
# (DOTNET_ROOT/PATH set by the caller) and ONEOCR_WEIGHTS and `uv` for the scorer. Results: RUN_DIR/<set>/<page>.{txt,json}, RUN_DIR/scores.json, RUN_DIR/table.md.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
root="" out="" sets="" degree=0 extra=()
while [ $# -gt 0 ]; do
  case "$1" in
    --root) root="$2"; shift 2;;
    --out) out="$2"; shift 2;;
    --sets) sets="$2"; shift 2;;
    --degree) degree="$2"; shift 2;;
    --models|--families|--languages) extra+=("$1" "$2"); shift 2;;
    --hint|--resume) extra+=("$1" 1); shift;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
[ -n "$root" ] && [ -n "$out" ] || { echo "usage: ms_table.sh --root DEV_DIR --out RUN_DIR [options]" >&2; exit 2; }
mkdir -p "$out"
# ONEOCR_WEIGHTS: a directory holding the pinned files named in src/OneOcr.Models/models.json; they are embedded when the bench is built.
w=()
if [ -n "${ONEOCR_WEIGHTS:-}" ]; then
  w=(-p:OneOcrModelFile="$ONEOCR_WEIGHTS/crnn-v0-0.7.3.onm" -p:OneOcrDetectorFile="$ONEOCR_WEIGHTS/dbnet-lite-v1-0.3.2.onm" -p:OneOcrLanguageModelFile="$ONEOCR_WEIGHTS/charlm-v1.bin" -p:OneOcrWordFrequencyFile="$ONEOCR_WEIGHTS/wordfreq-v2.bin" -p:OneOcrScriptIdentifierFile="$ONEOCR_WEIGHTS/script-id-v1-0.2.0.onm")
fi
dotnet build "$repo/bench/OneOcr.Bench" -c Release -v quiet -clp:NoSummary ${w[@]+"${w[@]}"}
ARGS=(ms --root "$root" --out "$out" --degree "$degree")
[ -n "$sets" ] && ARGS+=(--sets "$sets")
dotnet run --no-build -c Release --project "$repo/bench/OneOcr.Bench" -- "${ARGS[@]}" ${extra[@]+"${extra[@]}"}
cd "$repo/bench"
uv run python scripts/ms_compare.py --truth-root "$root" --hyp "$out" --json "$out/scores.json" ${sets:+--sets "$sets"} | tee "$out/table.md"
