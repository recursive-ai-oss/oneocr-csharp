#!/usr/bin/env bash
# doc_cand.sh PREV_NAME NAME -- reads, with the scan on, the pages listed in ~/oneocr/refine/PREV_NAME/<group>.ids into ~/oneocr/refine/NAME (then NAME's own ids are written).
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH=$HOME/ci-dotnet/10.0.403:$PATH DOTNET_ROOT=$HOME/ci-dotnet/10.0.403
export BENCH_DLL=${BENCH_DLL:-$HOME/oneocr/refine/art9/bin/OneOcr.Bench/release/OneOcr.Bench.dll} DEGREE=${DEGREE:-8}
prev=$HOME/oneocr/refine/$1; out=$HOME/oneocr/refine/$2
for g in v4 v5 fin; do
  GROUPS_TO_RUN=$g IDS=$prev/$g.ids NO_MS=1 G1=$g bash bench/scripts/doc_run.sh $2
done
GROUPS_TO_RUN=ms MODELS_DIR=$HOME/oneocr/refine/models bash bench/scripts/pin_run.sh $out --scantrace 1 --ids $prev/ms.ids
python3 bench/scripts/scan_ids.py $out
