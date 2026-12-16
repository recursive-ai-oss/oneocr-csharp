#!/usr/bin/env python3
"""Contact sheet of the photographs with the most misses of one cause: truth boxes (green: hit, red: missed), finder windows (blue), found lines (yellow).

    python -m eval.display_pool_causes_viz --pool POOL --dump DUMP.json --causes CAUSES.json --cause no_window --source wikimedia_commons --n 12 --out OUT.jpg
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--causes", required=True)
    ap.add_argument("--cause", required=True)
    ap.add_argument("--source", default="wikimedia_commons")
    ap.add_argument("--refiner", default="oofref")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = json.loads(Path(a.causes).read_text())["rows"]
    dump = json.loads(Path(a.dump).read_text())
    count = Counter(r["photo"] for r in rows if r["cause"] == a.cause and r["source"] == a.source)
    pool = Path(a.pool)
    tiles = []
    for pid, _ in count.most_common(a.n):
        t = json.loads((pool / "truth" / f"{pid}.json").read_text())
        img = Image.open(pool / "pages" / t["image"]).convert("RGB")
        d = ImageDraw.Draw(img)
        cause = {i: r["cause"] for i, r in enumerate([r for r in rows if r["photo"] == pid])}
        for w in dump[pid]["windows"]:
            d.rectangle(w, outline=(40, 90, 255), width=4)
        for p in dump[pid]["lines"][a.refiner]:
            d.rectangle(p, outline=(255, 220, 0), width=3)
        for i, b in enumerate(dump[pid]["truth"]):
            d.rectangle(b, outline=(0, 220, 0) if cause[i] == "hit" else (255, 0, 0), width=3)
        img.thumbnail((640, 480))
        tiles.append(img)
    cols = 3
    rows_n = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 640, rows_n * 480), (30, 30, 30))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % cols) * 640, (i // cols) * 480))
    sheet.save(a.out, quality=85)


if __name__ == "__main__":
    main()
