#!/usr/bin/env bash
# Apple Vision rows for the multi-script sets: for every set the recognition language that matches it, when this macOS's Vision lists it
# (`vision-ocr --list`); sets of other languages are recorded in OUT/NOT-OFFERED.txt. Accurate level, language correction off and on.
#
#   bash vision/run_ms.sh PAGES OUT        # PAGES/<set>/*.png|jpg; SETS="a b" limits the sets
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
pages="$1"; out="$2"
mkdir -p "$out"
swiftc -O "$here/main.swift" -o "$out/vision-ocr"
{ sw_vers; sysctl -n hw.model machdep.cpu.brand_string hw.ncpu; uptime; } > "$out/environment.txt"
"$out/vision-ocr" --list --level accurate > "$out/languages-accurate.txt"
# candidates per set language, in order of preference; the first that Vision lists is used
cand() { case "$1" in zhhans) echo "zh-Hans";; zhhant) echo "zh-Hant";; ja) echo "ja-JP ja";; ko) echo "ko-KR ko";; ar) echo "ar-SA ar";;
  fa) echo "fa-IR fa";; ur) echo "ur-PK ur";; he) echo "he-IL he";; hi) echo "hi-IN hi";; bn) echo "bn-IN bn";; ta) echo "ta-IN ta";; te) echo "te-IN te";;
  gu) echo "gu-IN gu";; pa) echo "pa-IN pa";; kn) echo "kn-IN kn";; ml) echo "ml-IN ml";; or) echo "or-IN or";; esac; }
for set in ${SETS:-$(cd "$pages" && ls -d ms-*/ | tr -d /)}; do
  l="${set#ms-}"; l="${l%%-*}"
  code=""
  for c in $(cand "$l"); do grep -qx "$c" "$out/languages-accurate.txt" && { code="$c"; break; }; done
  if [[ -z "$code" ]]; then grep -qx "$l" "$out/NOT-OFFERED.txt" 2>/dev/null || echo "$l" >> "$out/NOT-OFFERED.txt"; continue; fi
  for corr in off on; do
    [[ -e "$out/accurate-corr$corr/$set/timing.json" ]] && continue
    "$out/vision-ocr" --pages "$pages/$set" --out "$out/accurate-corr$corr/$set" --level accurate --correction "$corr" --lang "$code"
  done
done
