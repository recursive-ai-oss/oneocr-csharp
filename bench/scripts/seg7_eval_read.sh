#!/usr/bin/env bash
# The single read of the real-photo display set (seg7-real-eval-v2) and, when present, the eval-only photos of the issue reporter.
#
#   REC=<recognizer container> bash bench/scripts/seg7_eval_read.sh NAME [OneOcr.Bench ms options]
#
# REFINER names the display refiner file (default ${ONEOCR_HOME:-~/oneocr}/exports/refiner-0.2.0/refiner-0.2.0.onm, hash-checked against REFINER_SHA256, default the
# 0.2.0 hash; REFINER=none reads without one). The real-photo table and the reporter's photos are scored in the same run.
#
# Needs BENCH_DLL (built OneOcr.Bench.dll). REAL_ROOT is a directory holding seg7-real-eval-v2 (default ~/oneocr/refine/roots/real); REPORTER_ROOT, when
# it exists, holds set/pages/*.jpg and truth/*.txt. Output under ~/oneocr/refine/eval/NAME. Redo with another recognizer by changing REC and NAME.
set -euo pipefail
name=${1:?usage: seg7_eval_read.sh NAME [ms options]}
shift
rec=${REC:?set REC to the recognizer container}
export PATH=$HOME/ci-dotnet/10.0.403:$PATH DOTNET_ROOT=$HOME/ci-dotnet/10.0.403 DOTNET_NOLOGO=1
dll=${BENCH_DLL:?set BENCH_DLL}
out=${EVAL_OUT:-$HOME/oneocr/refine/eval}/$name
degree=${DEGREE:-4}
refiner=${REFINER:-${ONEOCR_HOME:-$HOME/oneocr}/exports/refiner-0.2.0/refiner-0.2.0.onm}
if [[ $refiner != none ]]; then
  want=${REFINER_SHA256:-aed1e77dbab7291261c79e7b0ca13cea127de7f0f6521db9d69edcc8eb9c87ae}
  [[ $(sha256sum "$refiner" | cut -d' ' -f1) == "$want" ]] || { echo "refiner hash mismatch: $refiner" >&2; exit 1; }
fi
set -- --refiner "$refiner" "$@"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$here"
export REAL_ROOT=${REAL_ROOT:-$HOME/oneocr/refine/roots/real}
mkdir -p "$out/real"
dotnet "$dll" ms --root "$REAL_ROOT" --out "$out/real" --degree "$degree" --resume 1 --recognizer "$rec" "$@" 2>&1 | tail -n 3
(cd bench && python3 -m oneocr_bench.seg7_real_table --truth "$REAL_ROOT/seg7-real-eval-v2" --engine "ours=$out/real/seg7-real-eval-v2" 2>&1 | tail -n 12) | tee "$out/real.txt"
if [[ -d ${REPORTER_ROOT:-/nonexistent} ]]; then
  mkdir -p "$out/reporter"
  dotnet "$dll" ms --root "$REPORTER_ROOT" --out "$out/reporter" --degree "$degree" --resume 1 --recognizer "$rec" "$@" 2>&1 | tail -n 3
  python3 bench/scripts/reporter_score.py "$REPORTER_ROOT/truth" "$out/reporter/$(ls "$REPORTER_ROOT" | grep -v truth | head -n 1)" | tee "$out/reporter.txt"
fi
