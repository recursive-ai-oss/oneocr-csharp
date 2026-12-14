#!/usr/bin/env bash
# Reads every document dev set with one pin set, for pin_compare.py.
#
#   bench/scripts/pin_run.sh OUT_DIR [OneOcr.Bench ms options, e.g. --detector F --recognizer F]
#
# Sets read, each under OUT_DIR/<group>/<set>/ (group: v4, v5, fin, ms):
#   v4   bench-v4-dev       $V4_ROOT   [~/oneocr/dev/bench-v4-dev]
#   v5   bench-v5-real-dev  $V5_ROOT   [~/oneocr/dev/bench-v5-real-dev]
#   fin  fin-dev-v1         $FIN_ROOT  [~/oneocr/dev/fin-dev-v1]
#   ms   ms-dev-v1          $MS_ROOT   [~/oneocr/dev/ms-dev-v1]   (read with the family recognizers in $MODELS_DIR, when set)
# GROUPS (default "v4 v5 fin ms") picks groups, SETS filters set names (comma-separated parts), LIMIT caps pages per set.
# BENCH_DLL is the built OneOcr.Bench.dll. Pages already written are skipped (--resume), so a run can go in several chunks.
set -euo pipefail
out=${1:?usage: pin_run.sh OUT_DIR [ms options]}
shift
dll=${BENCH_DLL:?set BENCH_DLL to OneOcr.Bench.dll}
degree=${DEGREE:-4}
root_of() {
  case $1 in
    v4) echo "${V4_ROOT:-$HOME/oneocr/dev/bench-v4-dev}" ;;
    v5) echo "${V5_ROOT:-$HOME/oneocr/dev/bench-v5-real-dev}" ;;
    fin) echo "${FIN_ROOT:-$HOME/oneocr/dev/fin-dev-v1}" ;;
    ms) echo "${MS_ROOT:-$HOME/oneocr/dev/ms-dev-v1}" ;;
  esac
}
for g in ${GROUPS_TO_RUN:-v4 v5 fin ms}; do
  extra=()
  [[ $g == ms && -n ${MODELS_DIR:-} ]] && extra=(--models "$MODELS_DIR")
  [[ $g == ms ]] && extra+=(--hint 1)
  [[ -n ${SETS:-} ]] && extra+=(--sets "$SETS")
  [[ -n ${LIMIT:-} ]] && extra+=(--limit "$LIMIT")
  mkdir -p "$out/$g"
  dotnet "$dll" ms --root "$(root_of $g)" --out "$out/$g" --degree "$degree" --resume 1 "${extra[@]}" "$@" 2>&1 | tail -n 80
done
