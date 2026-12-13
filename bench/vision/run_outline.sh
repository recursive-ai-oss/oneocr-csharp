#!/usr/bin/env bash
# Apple Vision document outline rows: builds the CLI, then runs the document segmentation request and the rectangle request.
#   bash vision/run_outline.sh IMAGES OUT      # OUT/document/<id>.json, OUT/rectangles/<id>.json
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
images="$1"; out="$2"
mkdir -p "$out"
swiftc -O "$here/outline.swift" -o "$out/vision-outline"
{ sw_vers; sysctl -n hw.model machdep.cpu.brand_string hw.ncpu; uptime; } > "$out/environment.txt"
for req in document rectangles; do
  "$out/vision-outline" --images "$images" --out "$out/$req" --request "$req"
done
uptime >> "$out/environment.txt"
