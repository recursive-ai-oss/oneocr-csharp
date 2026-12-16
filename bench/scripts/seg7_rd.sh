#!/usr/bin/env bash
# rd.sh NAME [ms options]  -- reads the real dev sets (realdev1, rd2-*, yandex-held) with the given options, then scores recall per set.
# env: SETS_RE (default all), REC (recognizer file), P (parallel sets, default 4), DEG (degree per process, default 2)
export PATH=$HOME/ci-dotnet/10.0.403:$PATH DOTNET_ROOT=$HOME/ci-dotnet/10.0.403 DOTNET_NOLOGO=1
dll=${BENCH_DLL:-$HOME/oneocr/display/bin/OneOcr.Bench/release/OneOcr.Bench.dll}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
name=$1; shift
out=${OUT_ROOT:-$HOME/oneocr/display/rdout}/$name
root=${RD_ROOT:-$HOME/oneocr/display/roots/rd}
REC=${REC:?set REC to the recognizer container}
mkdir -p $out
cd $root
ls | grep -E "${SETS_RE:-.}" | xargs -P ${P:-4} -I{} bash -c "dotnet $dll ms --root $root --out $out --degree ${DEG:-2} --resume 1 --sets {} --recognizer $REC $* > $out/{}.log 2>&1"
cd "$repo"
args=()
for s in $(ls $root | grep -E "${SETS_RE:-.}"); do args+=(--set "$s=$root/$s/truth:$out/$s"); done
python3 bench/scripts/seg7_dev_recall.py "${args[@]}" --json $out/recall.json | tee $out/recall.txt
