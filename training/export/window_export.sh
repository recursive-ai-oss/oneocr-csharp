#!/bin/sh
# Exports a display window finder checkpoint to the model container and writes its parity fixtures (tiles plus one whole picture at the
# finder's canvas).
#   . gen/joint_env.sh && sh export/window_export.sh CHECKPOINT OUT_DIR VERSION RUN_MANIFEST PAGES_DIR CANVAS
# PAGES_DIR holds the images the fixtures are cut from; CANVAS is the long side the finder reads a photograph at.
set -e
CK=$1; O=$2; V=$3; M=$4; P=$5; C=$6
mkdir -p "$O"
uv run python -m export.dbnet --checkpoint "$CK" --out "$O/winfind-$V.onm" --version "$V" --run-manifest "$M" --exclude-classes form_field,checkbox \
  --postprocess '{"text_threshold":0.3,"text_expand":0.4,"layout_threshold":0.5,"layout_expand":0.85}'
(cd "$O" && sha256sum "winfind-$V.onm" > SHA256SUMS)
uv run python -m parity.dbnet_fixtures --model "$O/winfind-$V.onm" --pages "$P" --out "$O/parity" --photo-long "$C"
uv run python -m parity.dbnet_postprocess --fixtures "$O/parity" --model "$O/winfind-$V.onm"
du -sh "$O/parity"
