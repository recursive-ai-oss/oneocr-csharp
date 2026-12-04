#!/usr/bin/env bash
# Pushes the eleven packages (and their symbols packages) to nuget.org, dependencies first: the weights package, the core, the four
# script families (they depend on the core), then the packages built on the core. NUGET_API_KEY holds the key. With DRY_RUN=1 it
# only prints what it would push.
#
#   NUGET_API_KEY=... tools/ci/push-packages.sh <packages directory> <version>
#   DRY_RUN=1 tools/ci/push-packages.sh <packages directory> <version>
set -euo pipefail
dir=${1:?usage: push-packages.sh <packages directory> <version>}
version=${2:?usage: push-packages.sh <packages directory> <version>}
ids=(OneOcr.Models OneOcr OneOcr.Models.Cjk OneOcr.Models.Arabic OneOcr.Models.Hebrew OneOcr.Models.Indic
     OneOcr.Models.Documents OneOcr.Llm OneOcr.Training OneOcr.Pdf OneOcr.Tool)
if [[ ${DRY_RUN:-} == 1 ]]; then
  for id in "${ids[@]}"; do echo "RecursiveAI.$id.$version"; done
  exit 0
fi
# --no-symbols: pushing a .nupkg would otherwise also push the .snupkg beside it.
for id in "${ids[@]}"; do
  dotnet nuget push "$dir/RecursiveAI.$id.$version.nupkg" --api-key "$NUGET_API_KEY" --no-symbols \
    --source https://api.nuget.org/v3/index.json --skip-duplicate
done
for id in "${ids[@]}"; do
  # The family packages hold no code and have no symbols package.
  [[ -f $dir/RecursiveAI.$id.$version.snupkg ]] || continue
  dotnet nuget push "$dir/RecursiveAI.$id.$version.snupkg" --api-key "$NUGET_API_KEY" \
    --source https://api.nuget.org/v3/index.json --skip-duplicate
done
