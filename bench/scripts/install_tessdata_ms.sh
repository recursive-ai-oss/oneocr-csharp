#!/usr/bin/env bash
# Downloads the `tessdata_best` models for the multi-script rows into ~/tools/tesseract/best-ms (the stock Tesseract 5 binary is
# installed by install_tesseract.sh). Only the stock models of that repository, pinned at a release tag, are fetched; every file is checked
# against ms-tessdata.sha256 (written by `install_tessdata_ms.sh --record` on first use). Black-box use only: the files are given to the
# binary with --tessdata-dir and nothing else reads them.
set -euo pipefail
tag=4.1.0
dest=${1:-$HOME/tools/tesseract/best-ms}
here=$(cd "$(dirname "$0")/.." && pwd)
langs="chi_sim chi_tra chi_sim_vert chi_tra_vert jpn jpn_vert kor ara fas urd heb hin ben tam tel guj pan kan mal ori eng osd"
mkdir -p "$dest"
for l in $langs; do
  [ -s "$dest/$l.traineddata" ] || curl -sSfL -o "$dest/$l.traineddata" "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/$tag/$l.traineddata"
done
if [ "${2:-}" = "--record" ]; then
  (cd "$dest" && sha256sum $(for l in $langs; do echo $l.traineddata; done)) > "$here/ms-tessdata.sha256"
else
  (cd "$dest" && sha256sum -c "$here/ms-tessdata.sha256")
fi
echo "tessdata_best $tag in $dest"
