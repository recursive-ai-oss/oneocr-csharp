#!/bin/sh
# Exports the finders and refiners continued on generated in-scene pictures (configs/dbnet-poolai.yaml, dbnet-refinew3.yaml): one container per
# fold and one trained on every fold, each with parity fixtures and a SHA256SUMS file.
#   . gen/joint_env.sh && sh export/scene2_export.sh FINDER_OUT REFINER_OUT PAGES_DIR [FINDER_VERSION] [REFINER_VERSION]
set -e
FO=${1:?finder out dir}; RO=${2:?refiner out dir}; P=${3:?parity pages dir}; FV=${4:-0.3.0}; RV=${5:-0.6.0}
for F in f0 f1 f2 f3 fall; do
  R=$ONEOCR_HOME/runs
  FD=$FO/folds/$F; FN=$FV-$F; RD=$RO/folds/$F; RN=$RV-$F
  if [ "$F" = "fall" ]; then FD=$FO/all; FN=$FV; RD=$RO/all; RN=$RV; fi
  sh export/window_export.sh "$R/dbnet-poolai-$F/final.pt" "$FD" "$FN" "$R/dbnet-poolai-$F/run_manifest.json" "$P" 512
  TEXT_EXPAND=0.6 sh export/refiner_export.sh "$R/dbnet-refinew3-$F/final.pt" "$RD" "$RN" "$R/dbnet-refinew3-$F/run_manifest.json" "$P"
done
for D in "$FO" "$RO"; do
  (cd "$D" && find . -name '*.onm' -not -path '*/parity/*' | sort | xargs sha256sum > SHA256SUMS)
  cat "$D/SHA256SUMS"
done
