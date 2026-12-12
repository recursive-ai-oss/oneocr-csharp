#!/bin/sh
# Runs the whole keep chain for generated device photos on the worker and assembles the pool.
# usage: label/seg7_ai_chain.sh CELLS_DIR WORK_DIR   (CELLS_DIR holds cells.jsonl and images/)
set -e
export PATH=$HOME/.local/bin:$PATH HF_HOME=${HF_HOME:-$HOME/oneocr/hf-cache} UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/oneocr/uv-cache}
C=$1; W=$2; mkdir -p "$W"
VLM="uv run --no-project --python 3.13 --with torch --with torchvision --with transformers --with accelerate --with pillow python"
PLAIN="uv run --no-project --python 3.13 --with numpy --with pillow python"
$VLM -m label.seg7_keepcheck --cells "$C/cells.jsonl" --images "$C/images" --out "$W/keep_all.jsonl" --batch 16
$VLM -m label.seg7_aiboxes --cells "$C/cells.jsonl" --keep "$W/keep_all.jsonl" --images "$C/images" --out "$W/ai_pool"
uv run python -m label.seg7_engine_agree --lines "$W/ai_pool/lines" --checkpoint "$SEG7_CKPT" --out "$W/agree.jsonl"
rm -rf "$W/pool"
$PLAIN -m gen.display_pool --ai "$W/ai_pool" --agree "$W/agree.jsonl" --yuva "$YUVA_OUT" --zenodo "$ZEN_OUT" --out "$W/pool"
