#!/usr/bin/env bash
# Packs the eleven packages into <output directory> with the weights from <weights directory> (file names as in the manifests,
# which is how fetch-weights.sh writes them): the seven core packages, then the four script-family packages. The build hashes every
# weight file against its pin and stops on a mismatch; a missing file stops the pack.
#
#   tools/ci/pack.sh <output directory> <weights directory> [extra dotnet pack arguments]
#
# Pass --no-build when the projects were just built with the same weights (they are embedded at build time).
set -euo pipefail
out=${1:?usage: pack.sh <output directory> <weights directory>}
w=$(cd "${2:?usage: pack.sh <output directory> <weights directory>}" && pwd)
shift 2
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# Captured first so that a missing weight file stops the pack (a failure inside process substitution would go unnoticed).
env_lines=$(tools/ci/weights-env.sh "$w")
props=()
while read -r line; do props+=("-p:$line"); done <<< "$env_lines"
mkdir -p "$out"
for p in OneOcr.Models OneOcr OneOcr.Models.Documents OneOcr.Llm OneOcr.Training OneOcr.Pdf OneOcr.Tool; do
  dotnet pack "src/$p" -c Release "${props[@]}" -o "$out" "$@"
done
fam_lines=$(python3 -c '
import json, sys
for f in json.load(open("src/OneOcr.Models.Family/families.json"))["families"]:
    print(f["family"] + "=" + sys.argv[1] + "/" + f["asset"])' "$w")
fam=()
while read -r f; do fam+=("$f"); done <<< "$fam_lines"
tools/ci/pack-families.sh "$out" "${fam[@]}" -- "$@"
