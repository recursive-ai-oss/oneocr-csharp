#!/usr/bin/env bash
# Display recall for detector candidates: the 1.2.2 recognizers and a detector file per run (bench `ms --detector`), dev panels only (the sealed
# panels are read once, for the chosen candidate). Score with oneocr_bench.seg7_page_score.
#   eval/seg7_det_recall.sh ALPHA...      (candidates exported by train/receipt_candidates.sh into $ONEOCR_HOME/exports/dbnet-display)
set -uo pipefail
export PATH=~/dotnet10:$HOME/.local/bin:$PATH DOTNET_ROOT=~/dotnet10 DOTNET_PROCESSOR_COUNT=4
cd "$(dirname "$0")/../.."
H=${ONEOCR_HOME:-$HOME/oneocr}; W=${W:?set W to a directory holding the release weight files}; E=$H/exports/dbnet-display; O=$H/runs/seg7-det
export $(bash tools/ci/weights-env.sh "$W" | tr '\n' ' ')
nice -n 5 dotnet build bench/OneOcr.Bench -c Release -m:2 -v q -p:UseSharedCompilation=false -p:RepositoryCommit=${COMMIT:-local} -o $O/bin/bench-ms 2>&1 | grep -E 'error|Build succeeded' | head -3
for a in "$@"; do
  nice -n 5 dotnet $O/bin/bench-ms/OneOcr.Bench.dll ms --detector $E/det-a$a.onm --root $H/dev/seg7-dev-v1 --out $O/runs/det-a$a-dev \
    --families $W/cjk-0.1.7.onm,$W/arabic-0.1.1.onm,$W/hebrew-0.1.0.onm,$W/indic-0.1.1.onm --degree 4 2>&1 | tail -1
done
