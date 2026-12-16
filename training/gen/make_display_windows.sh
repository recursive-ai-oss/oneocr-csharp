#!/bin/sh
# Builds the whole-picture training data of the display window finder (configs/dbnet-winfind*.yaml): one directory per source.
#   . gen/joint_env.sh && sh gen/make_display_windows.sh OUT
# Inputs: ONEOCR_SCAN_REAL, a gen.display_scan_crops directory of real display photographs (held-out photos already left out; whole pictures
# and window-free tiles are taken from it), the generated device photographs of ONEOCR_DISPLAY_POOL (generated photographs only; the pool
# also holds a few real photos, which are left out so the real dev slices stay unseen), the synthetic device scenes and document pages.
set -e
OUT=${1:?output directory}
H=${ONEOCR_HOME:-$HOME/oneocr}
mkdir -p "$OUT"
uv run python -m gen.display_whole --src "${ONEOCR_SCAN_REAL:?a gen.display_scan_crops directory of real display photographs}" --out "$OUT/real" --neg-share 0.3 &
uv run python - <<EOF
import json, pathlib
root = pathlib.Path("${ONEOCR_DISPLAY_POOL}/detector/train/truth")
ids = [p.stem for p in sorted(root.glob("ai-*.json"))]
pathlib.Path("$OUT/ai-ids.json").write_text(json.dumps({"ai": ids}))
print(len(ids), "generated photographs")
EOF
uv run python -m gen.display_scan_crops --out "$OUT/ai" --display ai="${ONEOCR_DISPLAY_POOL}/detector:5000" --only "$OUT/ai-ids.json" --pos 0 --neg 1 &
uv run python -m gen.display_scan_crops --out "$OUT/scene" --display scene="$ONEOCR_DISPLAY_SCENES:3000" --pos 0 --neg 1 &
uv run python -m gen.display_scan_crops --out "$OUT/docs" --doc-tiles 1 \
  --docs pages-light="$ONEOCR_PAGES:$H/cache/pages-{split}.json:900" pages-dark="$ONEOCR_PAGES_DARK:$H/cache/pages-dark-{split}.json:500" \
  cord="$ONEOCR_DATASETS:900" &
wait
# zoomed-out copies of the real and generated pictures, so small displays are common (round 2 of the finder)
uv run python -m gen.display_far_scenes --src "$OUT/real" --out "$OUT/real-far" --scale-min 0.3 --scale-max 0.65 --seed 206 &
uv run python -m gen.display_far_scenes --src "$OUT/ai" --out "$OUT/ai-far" --scale-min 0.3 --scale-max 0.65 --cap 6000 --seed 207 &
wait
