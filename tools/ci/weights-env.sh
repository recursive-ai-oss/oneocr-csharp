#!/usr/bin/env bash
# Prints the MSBuild properties that embed the weights in <weights directory>, one NAME=path per line, with the file names the
# models.json manifests give. The build reads each name from the environment or from -p:, hashes the file against its pin and
# stops on a mismatch. Every file is required, the script identifier included: a missing file is an error here, so a release can
# never be packed without it. The only exceptions are the entries the manifest marks "optional" (the document outline models and the
# candidate ranker): a missing file leaves that property unset and the package is built without it. Plain shell tools only, so it runs on every CI runner.
#
#   tools/ci/weights-env.sh <weights directory> >> "$GITHUB_ENV"
set -euo pipefail
dir=${1:?usage: weights-env.sh <weights directory>}
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
prop() {
  case $1 in
    recognizer) echo OneOcrModelFile ;;
    detector) echo OneOcrDetectorFile ;;
    language-model) echo OneOcrLanguageModelFile ;;
    word-frequencies) echo OneOcrWordFrequencyFile ;;
    script-identifier) echo OneOcrScriptIdentifierFile ;;
    display-refiner) echo OneOcrDisplayRefinerFile ;;
    display-window-finder) echo OneOcrDisplayWindowFinderFile ;;
    display-recognizer) echo OneOcrDisplayRecognizerFile ;;
    extractor) echo OneOcrDocumentModelFile ;;
    document-outline-1) echo OneOcrDocumentOutline1File ;;
    document-outline-2) echo OneOcrDocumentOutline2File ;;
    document-outline-3) echo OneOcrDocumentOutline3File ;;
    document-outline-4) echo OneOcrDocumentOutline4File ;;
    document-ranker) echo OneOcrDocumentRankerFile ;;
    *) echo "unknown role $1" >&2; return 1 ;;
  esac
}
for manifest in src/OneOcr.Models/models.json src/OneOcr.Models.Documents/models.json; do
  # role, asset and optional flag of each entry, one line per entry.
  awk '/"role"/ { gsub(/.*"role": *"|".*/, ""); role=$0 } /"asset"/ { gsub(/.*"asset": *"|".*/, ""); asset=$0 } /"optional"/ { opt=1 } /^    }/ { if (role != "") print role, asset, (opt ? "optional" : "required"); role=""; asset=""; opt=0 }' "$manifest" | while read -r role asset flag; do
    if [[ ! -f $dir/$asset ]]; then
      if [[ $flag == optional ]]; then continue; fi
      echo "weights-env: $dir/$asset is missing" >&2; exit 1
    fi
    echo "$(prop "$role")=$dir/$asset"
  done
done
