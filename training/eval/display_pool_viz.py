#!/usr/bin/env python3
"""Draws truth readouts (green) and proposed windows (red) on pool photographs, to look at what a finder misses.

python -m eval.display_pool_viz --pool POOL --missed FILE --out DIR [--source S] [--n 12]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--missed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seen: dict = {}
    for m in json.loads(Path(a.missed).read_text()):
        if a.source and m["source"] != a.source:
            continue
        seen.setdefault(m["id"], m)
    for pid in list(seen)[: a.n]:
        t = json.loads((Path(a.pool) / "truth" / f"{pid}.json").read_text())
        img = Image.open(Path(a.pool) / "pages" / t["image"]).convert("RGB")
        d = ImageDraw.Draw(img)
        lw = max(2, img.width // 300)
        for ln in t["lines"]:
            d.polygon([tuple(p) for p in ln["quad"]], outline=(0, 255, 0), width=lw)
        for w in seen[pid]["windows"]:
            d.rectangle(w, outline=(255, 0, 0), width=lw)
        s = 800 / max(img.size)
        img.resize((round(img.width * s), round(img.height * s))).save(out / f"{pid}.jpg", quality=85)


if __name__ == "__main__":
    main()
