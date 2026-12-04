#!/usr/bin/env bash
# Packs the script-family packages (RecursiveAI.OneOcr.Models.<Family>) into <output directory>. Each file is checked against its pin in
# src/OneOcr.Models.Family/families.json before it is packed. The packages hold no code, so no symbols package is made.
#
#   tools/ci/pack-families.sh <output directory> Cjk=/path/cjk.onm Arabic=/path/arabic.onm ... [-- extra dotnet pack arguments]
set -euo pipefail
out=${1:?usage: pack-families.sh <output directory> Family=file ...}
shift
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p "$out"
out=$(cd "$out" && pwd)
families=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do families+=("$1"); shift; done
[ "${1:-}" = -- ] && shift
for f in "${families[@]}"; do
  dotnet pack src/OneOcr.Models.Family -c Release -p:OneOcrFamilyName="${f%%=*}" -p:OneOcrFamilyModelFile="${f#*=}" -p:IncludeSymbols=false -o "$out" "$@"
done
