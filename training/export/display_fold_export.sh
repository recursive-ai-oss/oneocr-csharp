#!/usr/bin/env bash
# Exports a fold display recognizer (or the all-photographs candidate) as a model container with parity fixtures.
#   export/display_fold_export.sh FOLD CURVE_DIR OUT_DIR VERSION
# FOLD is 0..3 or `all`; the checkpoint is the run's last one. CURVE_DIR holds the out-of-fold curves of export.display_fold_curves. The dev crops
# for the fp32 vs fp16 comparison and the parity fixtures are the real display validation rows (`val` of the real-display line build), which are not
# pool photographs. Needs ONEOCR_HOME.
set -euo pipefail
cd "$(dirname "$0")/.."
f=$1 curves=$2 out=$3 ver=$4
H=${ONEOCR_HOME:-$HOME/oneocr}
mkdir -p "$out" "$out/dev/images"
V=$H/data/real-display-lines3/val
uv run python - "$V" "$out/dev" <<'PY'
import json, os, sys
from PIL import Image
src, dst = sys.argv[1:3]
rows = [json.loads(l) for l in open(f"{src}/labels.jsonl") if l.strip()]
with open(f"{dst}/labels.jsonl", "w") as w:
    for r in rows:
        r["vis"] = r["text"]
        with Image.open(f"{src}/images/{r['id']}.png") as im:
            r["w"], r["h"] = im.size
        w.write(json.dumps(r) + "\n")
        link = f"{dst}/images/{r['id']}.png"
        if not os.path.lexists(link):
            os.symlink(f"{src}/images/{r['id']}.png", link)
PY
mkdir -p "$out/devparent"; ln -sfn "$out/dev" "$out/devparent/seg7"
ck=$H/runs/seg7-v3-$f/final.pt
uv run python -m export.family --checkpoint "$ck" --family seg7 --calibration "$curves/calibration-f$f.json" --out "$out/seg7-v3-f$f-$ver.onm" \
  --version "$ver" --name seg7-v3 --dev "$out/devparent" --report "$out/export-report.json" >/dev/null
uv run python -m parity.fixtures --model "$out/seg7-v3-f$f-$ver.onm" --data "$out/dev" --out "$out/parity" --n 24 --max-width 640 >/dev/null
(cd "$out" && sha256sum seg7-v3-f$f-$ver.onm | tee SHA256SUMS)
