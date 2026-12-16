#!/usr/bin/env bash
# doc_base.sh CAND_NAME BASE_NAME (under ~/oneocr/refine)  -- reads, with the refiner off, the pages the scan ran on in CAND_DIR (see scan_ids.py); BASE_DIR then holds those pages only.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH=$HOME/ci-dotnet/10.0.403:$PATH DOTNET_ROOT=$HOME/ci-dotnet/10.0.403
export BENCH_DLL=${BENCH_DLL:-$HOME/oneocr/refine/art9/bin/OneOcr.Bench/release/OneOcr.Bench.dll} DEGREE=${DEGREE:-8}
cand=$HOME/oneocr/refine/$1; base=$HOME/oneocr/refine/$2
for g in v4 v5 fin; do
  GROUPS_TO_RUN=$g IDS=$cand/$g.ids REFINER_NONE=1 NO_MS=1 G1=$g bash bench/scripts/doc_run.sh $2
done
GROUPS_TO_RUN=ms MODELS_DIR=$HOME/oneocr/refine/models bash bench/scripts/pin_run.sh $base --refiner none --ids $cand/ms.ids
