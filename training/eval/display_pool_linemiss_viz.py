#!/usr/bin/env python3
"""Draws, for pool photographs a refiner misses a readout on, the truth boxes (green), the finder's windows (red)
and the found lines (blue).

python -m eval.display_pool_linemiss_viz --pool POOL --dump DUMP.json --refiner NAME --out DIR [--source S] [--n 12]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from eval.display_pool_read import match


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--refiner", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for pid, d in sorted(json.loads(Path(a.dump).read_text()).items()):
        if a.source and d["source"] != a.source:
            continue
        pred = d["lines"].get(a.refiner)
        if pred is None or len(match(d["truth"], pred)) == len(d["truth"]):
            continue
        t = json.loads((Path(a.pool) / "truth" / f"{pid}.json").read_text())
        img = Image.open(Path(a.pool) / "pages" / t["image"]).convert("RGB")
        dr = ImageDraw.Draw(img)
        w = max(2, img.width // 300)
        for b in d["windows"]:
            dr.rectangle(b, outline=(230, 30, 30), width=w)
        for b in d["truth"]:
            dr.rectangle(b, outline=(30, 200, 30), width=w)
        for b in pred:
            dr.rectangle(b, outline=(40, 80, 255), width=w)
        s = 900 / max(img.size)
        img.resize((round(img.width * s), round(img.height * s))).save(out / f"{pid}.png")
        n += 1
        if n >= a.n:
            break
    print(n, "pictures in", out)


if __name__ == "__main__":
    main()
