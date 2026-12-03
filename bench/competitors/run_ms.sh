#!/usr/bin/env bash
# PaddleOCR rows for the multi-script sets: for every set the package's own recognizer for the set's language (documented `lang` codes),
# plus its default pipeline (PP-OCRv6) on the Chinese and Japanese sets. Languages the package offers no recognizer for are listed in
# OUT/NOT-OFFERED.txt and skipped. Accuracy only (text and boxes); a set with a timing.json is skipped, so the script resumes.
#
#   PAGES_ROOT=DIR bash competitors/run_ms.sh OUT        # DIR holds <set>/pages; SETS limits the sets; THREADS (default 8); LIMIT reads only the first N pages of every set (the page files sort by id, so the subset is fixed)
set -uo pipefail
out="${1:?output directory}"
root="${ROOT:-$HOME/oneocr/bench/competitors}"
pages="${PAGES_ROOT:?directory with the sets}"
threads="${THREADS:-8}"
here="$(cd "$(dirname "$0")" && pwd)"
export PADDLE_PDX_CACHE_HOME="$root/cache/paddlex" PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
sets="${SETS:-$(for d in "$pages"/ms-*/; do [[ -d "$d/pages" ]] && basename "$d"; done)}"
declare -A CODE=([zhhans]=ch [zhhant]=chinese_cht [ja]=japan [ko]=korean [ar]=ar [fa]=fa [ur]=ur [hi]=hi [ta]=ta [te]=te [kn]=kn)
mkdir -p "$out"
for set in $sets; do
  l="${set#ms-}"; l="${l%%-*}"
  variants=()
  [[ -n "${CODE[$l]:-}" ]] && variants+=("lang:${CODE[$l]}")
  [[ $l == zhhans || $l == zhhant || $l == ja ]] && variants+=(v6-default)
  if [[ ${#variants[@]} -eq 0 ]]; then grep -qx "$l" "$out/NOT-OFFERED.txt" 2>/dev/null || echo "$l" >> "$out/NOT-OFFERED.txt"; continue; fi
  for v in "${variants[@]}"; do
    d="$out/paddle-${v/:/-}/$set"
    [[ -e "$d/timing.json" ]] && continue
    nice -n 10 "$root/venv-paddle/bin/python" "$here/run.py" --engine paddle --variant "$v" --pages "$pages/$set/pages" --out "$d" \
        --threads "$threads" --det-side 1920 ${LIMIT:+--limit $LIMIT} 2>&1 | tail -1 | cut -c1-300
    [[ -e "$d/timing.json" ]] || echo "$set $v" >> "$out/FAILED.txt"  # the package could not run that recognizer
  done
done
