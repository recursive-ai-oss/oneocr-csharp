#!/bin/bash
# Cuts the web rows (language-edition Wikipedia pages) in four parallel groups; finished rows are skipped, so a run that hit its time limit is repeated as is.
#   ms_web.sh SPLIT SEEDS OUT_DIR [MINUTES]
# SEEDS is a seeds file or env:VARIABLE. Run from the repository root with ONEOCR_TEXT_ROOT and ONEOCR_FONT_ROOT set.
set -u
SPLIT=$1 SEEDS=$2 OUT=$3 MIN=${4:-26}
export PATH=$HOME/.local/bin:$PATH ONEOCR_TRAINING=$PWD/training
export PLAYWRIGHT_BROWSERS_PATH=${PLAYWRIGHT_BROWSERS_PATH:-$HOME/tools/playwright}
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
group() {
  g=$1; shift
  PYTHONPATH=. timeout "${MIN}m" uv run --no-project --with pyyaml --with pillow --with fonttools --with numpy --with playwright==1.55.0 \
    python -m oneocr_bench.ms_real web-cut --split "$SPLIT" --seeds "$SEEDS" --out "$OUT" --langs "$@" > "$OUT/web$g.log" 2>&1
}
group 0 zh-Hans ja ar &
group 1 zh-Hant ko fa ur &
group 2 hi bn ta te he &
group 3 gu pa kn ml or &
wait
tail -n 4 "$OUT"/web*.log
