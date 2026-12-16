#!/usr/bin/env bash
# Page-level display reading for recognizer x detector combinations, then the tables.
#
#   bench/scripts/display_tables.sh OUT_DIR "REC_NAME=FILE ..." "DET_NAME=FILE ..." [OneOcr.Bench ms options for every run]
#
# Reads the dev, tune and real-photo sets with every pair (an empty recognizer list or "-" keeps the bundled one), under
# OUT_DIR/<rec>+<det>/<set root>/, and prints for each: values found, exact line, line CER, detection recall, extra lines per panel
# (bench/oneocr_bench/seg7_page_score.py; the real set through seg7_real_table.py). Pages already written are skipped, so a run can go in chunks.
# ROOTS (default "dev tune real") picks sets. BENCH_DLL is the built OneOcr.Bench.dll; DEGREE defaults to 4.
set -euo pipefail
out=${1:?usage: display_tables.sh OUT_DIR "REC=FILE ..." "DET=FILE ..." [ms options]}
recs=${2:?recognizer list}
dets=${3:?detector list}
shift 3
dll=${BENCH_DLL:?set BENCH_DLL to OneOcr.Bench.dll}
degree=${DEGREE:-4}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
dev=${DEV_ROOT:-$HOME/oneocr/dev/seg7-dev-v2}
tune=${TUNE_ROOT:-$HOME/oneocr/dev/seg7-tune-v2}
real=${REAL_ROOT:-$HOME/oneocr/refine/roots/real}   # a root holding the set directory seg7-real-eval-v2
root_of() { case $1 in dev) echo "$dev" ;; tune) echo "$tune" ;; real) echo "$real" ;; esac; }
for r in $recs; do
  rn=${r%%=*}; rf=${r#*=}
  for d in $dets; do
    dn=${d%%=*}; df=${d#*=}
    extra=()
    [[ $rf != "-" && -n $rf && $r == *=* ]] && extra+=(--recognizer "$rf")
    [[ $df != "-" && -n $df && $d == *=* ]] && extra+=(--detector "$df")
    for g in ${ROOTS:-dev tune real}; do
      o="$out/$rn+$dn/$g"
      mkdir -p "$o"
      dotnet "$dll" ms --root "$(root_of $g)" --out "$o" --degree "$degree" --resume 1 "${extra[@]}" "$@" 2>&1 | tail -n 3
      cd "$here"
      if [[ $g == real ]]; then
        echo "== $rn+$dn real"; python3 -m oneocr_bench.seg7_real_table --truth "$real/seg7-real-eval-v2" --engine "ours=$o/seg7-real-eval-v2" 2>&1 | tail -n 8
      else
        echo "== $rn+$dn $g"
        truths=(); for t in "$(root_of $g)"/*/; do [[ -d $t/truth ]] && truths+=(--truth "$t"); done
        python3 -m oneocr_bench.seg7_page_score "${truths[@]}" --hyp "$o" 2>&1 | tail -n 14
      fi
    done
  done
done
