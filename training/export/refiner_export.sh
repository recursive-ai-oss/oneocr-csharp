#!/bin/sh
# Exports a display-refiner checkpoint to the model container and writes its parity fixtures.
#   . gen/joint_env.sh && sh export/refiner_export.sh CHECKPOINT OUT_DIR VERSION RUN_MANIFEST PAGES_DIR
# PAGES_DIR holds the images the fixtures are cut from (a scan-crop directory's val/images).
# TEXT_EXPAND (default 0.4) is the post-processing box growth written to the manifest; TEXT_THRESHOLD (default 0.3) likewise.
set -e
CK=$1; O=$2; V=$3; M=$4; P=$5
mkdir -p "$O"
uv run python -m export.dbnet --checkpoint "$CK" --out "$O/refiner-$V.onm" --version "$V" --run-manifest "$M" --exclude-classes form_field,checkbox \
  --postprocess '{"text_threshold":'"${TEXT_THRESHOLD:-0.3}"',"text_expand":'"${TEXT_EXPAND:-0.4}"',"layout_threshold":0.6,"layout_expand":0.85}'
(cd "$O" && sha256sum "refiner-$V.onm" > SHA256SUMS)
if [ -n "$P" ]; then
  uv run python -m parity.dbnet_fixtures --model "$O/refiner-$V.onm" --pages "$P" --out "$O/parity"
  uv run python -m parity.dbnet_postprocess --fixtures "$O/parity" --model "$O/refiner-$V.onm"
  du -sh "$O/parity"
fi
