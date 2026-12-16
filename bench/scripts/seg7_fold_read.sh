#!/usr/bin/env bash
# Reads the fold roots of seg7_fold_roots.py with each fold's own window finder and refiner (leave-the-fold-out models), or with fixed pins.
#
#   FINDER=fold|<file> REFINER=fold|<file> REC=<recognizer> DISPLAY_REC=<display recognizer> BENCH_DLL=<OneOcr.Bench.dll> \
#     bash bench/scripts/seg7_fold_read.sh NAME [OneOcr.Bench ms options]
#
# `fold` picks winfind-0.2.0-f<N>.onm and refiner-0.4.0-f<N>.onm from FOLD_MODELS (a directory holding winfind/ and refiner/ per-fold files) for fold N.
# FINDER and REFINER may also hold {F} (a per-fold file path).
# DISPLAY_REC may hold `{F}`, replaced by the fold number (one display recognizer per fold).
# Output: OUT/NAME/f<N>/<set>/<id>.json, scored per fold root with seg7_pool.py score --hyp OUT/NAME/f<N>.
set -euo pipefail
name=${1:?usage: seg7_fold_read.sh NAME [ms options]}
shift
export PATH=$HOME/ci-dotnet/10.0.403:$PATH DOTNET_ROOT=$HOME/ci-dotnet/10.0.403 DOTNET_NOLOGO=1
dll=${BENCH_DLL:?set BENCH_DLL}
roots=${FOLD_ROOTS:?set FOLD_ROOTS}
out=${OUT_ROOT:?set OUT_ROOT}/$name
fm=${FOLD_MODELS:-$HOME/oneocr/exports}
for f in ${FOLDS:-0 1 2 3}; do
  fin=${FINDER:-fold}; ref=${REFINER:-fold}
  [[ $fin == fold ]] && fin=$fm/winfind-0.2.0/folds/winfind-0.2.0-f$f.onm
  [[ $ref == fold ]] && ref=$fm/refiner-0.4.0/folds/f$f/refiner-0.4.0-f$f.onm
  fin=${fin//\{F\}/$f}; ref=${ref//\{F\}/$f}
  root=$roots/f$f
  drec=${DISPLAY_REC//\{F\}/$f}
  mkdir -p "$out/f$f"
  (cd "$root" && ls | grep -E "${SET_RE:-.}" | nice xargs -P "${P:-4}" -I{} bash -c "dotnet $dll ms --root $root --out $out/f$f --degree ${DEG:-2} --resume 1 --sets {} --recognizer $REC --refiner $ref --finder $fin --finderthr ${FINDERTHR:-0.3} --display-recognizer $drec $* > $out/f$f/{}.log 2>&1")
done
