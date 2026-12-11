#!/usr/bin/env bash
# Replay lines for the identifier's fine-tune: reduced multi-script train/dev packs and Latin-family packs, then the dev-crop layout
# <dev_root>/<family>/<language> that train/script_id.py reads. Resumable (finished packs are skipped).
set -euo pipefail
OUT="${ONEOCR_HOME:?}/data/idreplay"
cd "$(dirname "$0")/.."
uv run python -m gen.id_replay_cfg configs/lines-ms-v1.yaml "$OUT.yaml" --train "${TRAIN:-5000}" --dev "${DEV:-400}"
MS_JOBS="${JOBS:-4}" uv run python -m gen.ms_lines "$OUT.yaml" "$OUT/ms"
uv run python -m gen.id_latin "$OUT/latin" --n-train "${LATIN:-30000}"
ls "$OUT/ms" "$OUT/latin" | head -80
