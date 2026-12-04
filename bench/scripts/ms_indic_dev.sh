#!/usr/bin/env bash
# Reads the Indic dev sets (page level) with one Indic recognizer file and scores them beside Tesseract best.
#
#   ms_indic_dev.sh BENCH_DLL_DIR INDIC.onm OTHER_FAMILIES_DIR OUT [--langs te,kn,gu]
#
# BENCH_DLL_DIR  a built OneOcr.Bench with the pinned default models embedded
# INDIC.onm      the Indic recognizer under test
# OTHER_FAMILIES_DIR  directory with cjk-*.onm, arabic-*.onm and hebrew-*.onm, loaded beside it exactly as an installation would
# OUT            run directory: OUT/<set>/<page>.{txt,json}, then scores.json and table.md
# DEV_ROOT / REAL_ROOT  (environment) the dev set directories; sets ms-<lang>-{clean,scan,mixed} are read from DEV_ROOT, ms-<lang>-web from REAL_ROOT.
# Resumable: finished pages are skipped. Four reading processes, degree 4.
set -u
B=$1 INDIC=$2 OTHERS=$3 OUT=$4; shift 4
langs="hi,bn,ta,te,gu,pa,kn,ml,or"
[ "${1:-}" = "--langs" ] && langs=$2
fam="$(ls "$OTHERS"/cjk-*.onm "$OTHERS"/arabic-*.onm "$OTHERS"/hebrew-*.onm | paste -sd,),$INDIC"
mkdir -p "$OUT/logs"
here="$(cd "$(dirname "$0")/.." && pwd)"
declare -a g=("" "" "" "")
i=0
for l in ${langs//,/ }; do
  for c in clean scan mixed web; do
    root=$DEV_ROOT; [ "$c" = web ] && root=$REAL_ROOT
    g[$((i % 4))]="${g[$((i % 4))]} $root:ms-$l-$c"; i=$((i + 1))
  done
done
export DOTNET_ROOT=${DOTNET_ROOT:-$HOME/dotnet10} PATH=$HOME/dotnet10:$PATH DOTNET_CLI_TELEMETRY_OPTOUT=1
pids=()
for k in 0 1 2 3; do
  (for rs in ${g[$k]}; do
     nice dotnet "$B/OneOcr.Bench.dll" ms --root "${rs%%:*}" --out "$OUT" --sets "${rs##*:}" --families "$fam" --degree 4 --resume 1
   done) > "$OUT/logs/run$k.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
cd "$here" || exit 1
uv run python scripts/ms_compare.py --truth-root "$DEV_ROOT" --hyp "$OUT" --json "$OUT/scores-dev.json" --sets "${langs//,/-,}-" | tee "$OUT/table.md"
# the real-sourced rows have their own baseline file with another column layout: scores only, compared by hand against ms-real-dev-v1-baselines.md
uv run python scripts/ms_compare.py --truth-root "$REAL_ROOT" --hyp "$OUT" --json "$OUT/scores-real.json" --sets "${langs//,/-,}-" > /dev/null
