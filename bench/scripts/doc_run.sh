#!/usr/bin/env bash
# doc_run.sh NAME [LIMIT_MS]  -- reads v4, v5, fin and ms-dev (with families) with the display refiner scan on (default) into ~/oneocr/refine/NAME/<group>/<set>, with the scan trace.
# env: REFINER_NONE=1 reads with --refiner none; IDS=file restricts the pages (lines set/id).
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH=$HOME/ci-dotnet/10.0.403:$PATH DOTNET_ROOT=$HOME/ci-dotnet/10.0.403
export BENCH_DLL=${BENCH_DLL:-$HOME/oneocr/refine/art9/bin/OneOcr.Bench/release/OneOcr.Bench.dll} DEGREE=${DEGREE:-8}
name=$1
extra=(--scantrace 1)
[ -n "${REFINER_NONE:-}" ] && extra+=(--refiner none)
[ -n "${IDS:-}" ] && extra+=(--ids "$IDS")
GROUPS_TO_RUN="${G1:-v4 v5 fin}" bash bench/scripts/pin_run.sh ~/oneocr/refine/$name "${extra[@]}"
if [ -z "${NO_MS:-}" ]; then
  GROUPS_TO_RUN=ms MODELS_DIR=$HOME/oneocr/refine/models LIMIT=${LIMIT_MS:-6} bash bench/scripts/pin_run.sh ~/oneocr/refine/$name "${extra[@]}"
fi
