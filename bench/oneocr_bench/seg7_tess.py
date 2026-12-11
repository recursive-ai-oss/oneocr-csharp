"""Tesseract (stock `tessdata_best` eng model, black box) over the seven-segment display sets.

    python -m oneocr_bench.seg7_tess --root DEV_DIR --out RESULTS_DIR [--sets seg7-dev-lcd-clean ...] [--jobs 8]

Every page is read in page-segmentation modes 3, 6, 11 and 12 (one single-thread process per page), each into `RESULTS_DIR/<set>/psm<N>/`
as `<id>.txt` and `<id>.json` (lines with boxes), the layout `oneocr_bench.seg7_page_score` reads. The best mode is chosen per metric when
the table is built, as for the other sets.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import ms_tess

MODES = (3, 6, 11, 12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="*")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--model", default="eng")
    ap.add_argument("--tessdata", default=os.path.expanduser("~/tools/tesseract/best"))
    a = ap.parse_args()
    ms_tess.TESSDATA = a.tessdata
    for d in sorted(Path(a.root).iterdir()):
        if not (d / "pages").is_dir() or (a.sets and d.name not in a.sets):
            continue
        pages = sorted(p for p in (d / "pages").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        for psm in MODES:
            out = Path(a.out) / d.name / f"psm{psm}"
            out.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(a.jobs) as ex:
                list(ex.map(lambda p, psm=psm, out=out: ms_tess.run_page(p, a.model, psm, out / p.stem), pages))
            print(d.name, f"psm{psm}", len(pages), flush=True)


if __name__ == "__main__":
    main()
