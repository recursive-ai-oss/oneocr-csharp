#!/bin/sh
# Builds the page-scan crops for the display refiner (gen/display_scan_crops.py): one output directory per source, the groups cut in parallel.
#   . gen/joint_env.sh && sh gen/make_display_scan.sh OUT
# Inputs: ONEOCR_HOME/u199/pool4/{real,ai} (detector pages of real and generated display photos, held-out photos already left out) and the
# joint run's display scenes and document pages.
set -e
OUT=${1:?output directory}
H=${ONEOCR_HOME:-$HOME/oneocr}
P=${ONEOCR_POOL:-$H/u199/pool4}
mkdir -p "$OUT"
uv run python -m gen.display_scan_crops --out "$OUT/real" --display real="$P/real:5000" &
uv run python -m gen.display_scan_crops --out "$OUT/ai" --display ai="$P/ai:5000" &
uv run python -m gen.display_scan_crops --out "$OUT/scene" --display scene="$ONEOCR_DISPLAY_SCENES:3000" &
uv run python -m gen.display_scan_crops --out "$OUT/docs" --doc-tiles 2 \
  --docs pages-light="$ONEOCR_PAGES:$H/cache/pages-{split}.json:900" pages-dark="$ONEOCR_PAGES_DARK:$H/cache/pages-dark-{split}.json:500" \
  cord="$ONEOCR_DATASETS:900" &
wait
