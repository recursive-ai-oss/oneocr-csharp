#!/usr/bin/env bash
# refine_check.sh -- timing of the display scan and bit-identity of the scan path across degrees and instruction sets.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH=$HOME/ci-dotnet/10.0.403:$PATH DOTNET_ROOT=$HOME/ci-dotnet/10.0.403 DOTNET_NOLOGO=1
dll=${BENCH_DLL:-$HOME/oneocr/refine/art9/bin/OneOcr.Bench/release/OneOcr.Bench.dll}
rec=${REC:-$HOME/oneocr/exports/crnn-joint2/w0.8/crnn-v0-0.8.2-w0.8.onm}
rd=${RD_ROOT:-$HOME/oneocr/refine/roots/rd}
v4=${V4_ROOT:-$HOME/oneocr/dev/bench-v4-dev}
o=${CHECK_OUT:-$HOME/oneocr/refine/check}
rm -rf "$o"; mkdir -p "$o"
echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) cores $(nproc); load $(cut -d' ' -f1-3 /proc/loadavg)"
run() { # name root sets limit degree extra...
  local n=$1 root=$2 sets=$3 limit=$4 deg=$5; shift 5
  echo "== $n"; dotnet "$dll" ms --root "$root" --out "$o/$n" --degree "$deg" --sets "$sets" --limit "$limit" --recognizer "$rec" "$@" 2>&1 | tail -n 2
}
run disp-d1 "$rd" realdev1 20 1
run disp-d4 "$rd" realdev1 20 4
run disp-none-d1 "$rd" realdev1 20 1 --refiner none
run disp-none-d4 "$rd" realdev1 20 4 --refiner none
run clean-d1 "$v4" clean300-v4 10 1
run clean-none-d1 "$v4" clean300-v4 10 1 --refiner none
run clean-d4 "$v4" clean300-v4 10 4
run clean-none-d4 "$v4" clean300-v4 10 4 --refiner none
run layout-d1 "$v4" layout-real 10 1
run layout-none-d1 "$v4" layout-real 10 1 --refiner none
# identity: d1 vs d4 on the same pages; no AVX-512; no AVX2; scalar
for v in "" "DOTNET_EnableAVX512F=0" "DOTNET_EnableAVX2=0" "DOTNET_EnableHWIntrinsic=0"; do
  n=id-${v:-default}; lim=6; [ "$v" = DOTNET_EnableHWIntrinsic=0 ] && lim=2
  env $v dotnet "$dll" ms --root "$rd" --out "$o/$n" --degree 4 --sets realdev1 --limit $lim --recognizer "$rec" 2>&1 | tail -n 1
done
dotnet "$dll" ms --root "$rd" --out "$o/id-d1" --degree 1 --sets realdev1 --limit 6 --recognizer "$rec" 2>&1 | tail -n 1
base=$o/id-default/realdev1
for n in id-d1 id-DOTNET_EnableAVX512F=0 id-DOTNET_EnableAVX2=0 id-DOTNET_EnableHWIntrinsic=0; do
  same=0; diff=0
  for f in "$o/$n/realdev1/"*.json; do b=$(basename "$f"); [ "$b" = timing.json ] && continue
    if cmp -s "$f" "$base/$b"; then same=$((same+1)); else diff=$((diff+1)); fi; done
  echo "identity $n vs default d4: same $same different $diff"
done
