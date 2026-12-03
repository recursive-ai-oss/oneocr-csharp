#!/bin/bash
# Cuts the multi-script evaluation sets in four parallel groups; finished sets are skipped, so a run that hit its time limit is repeated as is.
#   ms_cut.sh NAME SPLIT SEEDS PARTS_DIR [MINUTES]
# SEEDS is a seeds file or env:VARIABLE (the sealed cut keeps its seed out of every file). Afterwards:
#   python -m oneocr_bench.ms_sets merge PARTS_DIR   and   python -m oneocr_bench.ms_sets lock DIR
# Run from the repository root with ONEOCR_TEXT_ROOT and ONEOCR_FONT_ROOT set (texts and fonts live outside the repository).
set -u
NAME=$1 SPLIT=$2 SEEDS=$3 PARTS=$4 MIN=${5:-26}
export PATH=$HOME/.local/bin:$PATH
cd "$(dirname "$0")/../../training"
group() {
  g=$1; shift
  sets=""
  for l in "$@"; do
    case $l in ms-*) sets="$sets $l" ;; *) for c in clean scan mixed; do sets="$sets ms-$l-$c"; done ;; esac
  done
  # shellcheck disable=SC2086
  PYTHONPATH=../bench timeout "${MIN}m" uv run --no-project --with pyyaml --with pillow --with fonttools --with numpy --with playwright==1.55.0 \
    python -m oneocr_bench.ms_sets cut --name "$NAME" --split "$SPLIT" --seeds "$SEEDS" --out "$PARTS/part$g" --sets $sets --count 30 \
    > "$PARTS/cut$g.log" 2>&1
}
mkdir -p "$PARTS"
group 0 zhhans zhhant ja ms-ja-vertical ms-zhhant-vertical &
group 1 ko ar fa ur he &
group 2 hi bn ta te &
group 3 gu pa kn ml or &
wait
tail -n 3 "$PARTS"/cut*.log
