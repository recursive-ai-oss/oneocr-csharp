#!/bin/sh
# Cuts the scan tiles of the photos gen.display_hard_mine found a missed readout on (real and generated photos), every tile that touches the display.
#   . gen/joint_env.sh && sh gen/make_display_hard.sh MINE_DIR OUT
# MINE_DIR holds mine-real.json and mine-ai.json (the miner's output); OUT gets real/ and ai/ in the scan-crop layout.
set -e
MINE=${1:?mine directory}
OUT=${2:?output directory}
H=${ONEOCR_HOME:-$HOME/oneocr}
P=${ONEOCR_POOL:-$H/u199/pool4}
mkdir -p "$OUT"
uv run python - "$MINE" "$OUT/only.json" <<'PY'
import json, sys
mine, out = sys.argv[1], sys.argv[2]
only = {}
for name in ("real", "ai"):
    d = json.load(open(f"{mine}/mine-{name}.json"))
    only[name] = sorted({c["photo"] for c in d["crops"] if c["missed"]})
json.dump(only, open(out, "w"))
print({k: len(v) for k, v in only.items()})
PY
uv run python -m gen.display_scan_crops --out "$OUT/real" --display real="$P/real:1000000" --only "$OUT/only.json" --pos 6 --neg 2 &
uv run python -m gen.display_scan_crops --out "$OUT/ai" --display ai="$P/ai:1000000" --only "$OUT/only.json" --pos 6 --neg 2 &
wait
