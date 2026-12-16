#!/bin/sh
# Exports the wide-window display refiners (configs/dbnet-refinew2.yaml): one container per fold and one trained on every fold, each with parity
# fixtures and a SHA256SUMS file.
#   . gen/joint_env.sh && sh export/refiner_wide_export.sh OUT_DIR PAGES_DIR [VERSION]
# The container's post-processing is text threshold 0.3 / text expand 0.6 (the growth the out-of-fold sweep picked for refiners of this family).
set -e
O=${1:?out dir}; P=${2:?parity pages dir}; V=${3:-0.5.0}
for F in f0 f1 f2 f3 fall; do
  D=$O/folds/$F; N=$V-$F
  if [ "$F" = "fall" ]; then D=$O/all; N=$V; fi
  TEXT_EXPAND=0.6 sh export/refiner_export.sh "$ONEOCR_HOME/runs/dbnet-refinew2-$F/final.pt" "$D" "$N" "$ONEOCR_HOME/runs/dbnet-refinew2-$F/run_manifest.json" "$P"
done
(cd "$O" && find . -name '*.onm' -not -path '*/parity/*' | sort | xargs sha256sum > SHA256SUMS)
cat "$O/SHA256SUMS"
