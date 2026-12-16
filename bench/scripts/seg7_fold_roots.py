"""Splits a pool root (see seg7_pool.py) into one root per fold of a fold assignment file.

    python bench/scripts/seg7_fold_roots.py --pool ROOT --folds folds.json --out OUT

OUT/f<N>/ gets, for every set directory of the pool, the pages and truth of the photos whose fold is N (hard links; a set with no photo in the fold gets no
directory). The assignment file maps `<origin>__<photo id>` to a fold; origins are dev1, dev2, eval2 and yh2, and the set directory suffixes of the pool are
dev1, dev2, eval and held2. Photos of the pool that the file does not list are put in OUT/unassigned/ and counted.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ORIGIN = {"dev1": "dev1", "dev2": "dev2", "eval": "eval2", "held2": "yh2"}


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    photos = json.loads(Path(a.folds).read_text())["photos"]
    pool, out = Path(a.pool), Path(a.out)
    counts: dict[str, int] = {}
    seen: set[str] = set()
    for sd in sorted(p for p in pool.iterdir() if p.is_dir()):
        origin = ORIGIN[sd.name.split("__")[1]]
        for page in sorted((sd / "pages").iterdir()):
            key = f"{origin}__{page.stem}"
            info = photos.get(key)
            bucket = f"f{info['fold']}" if info else "unassigned"
            seen.add(key)
            link(page, out / bucket / sd.name / "pages" / page.name)
            link(sd / "truth" / (page.stem + ".json"), out / bucket / sd.name / "truth" / (page.stem + ".json"))
            counts[bucket] = counts.get(bucket, 0) + 1
    print(counts, "listed but not in the pool:", len(set(photos) - seen))


if __name__ == "__main__":
    main()
