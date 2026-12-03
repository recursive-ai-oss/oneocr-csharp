"""Draws the truth boxes of a multi-script page on its image, to look at before trusting a cut.

    python -m oneocr_bench.ms_view SET_DIR PAGE_ID OUT.png [--max 1400]

Word ink boxes are red, line boxes blue; each line's index is written at its start (its logical start: the right end for right-to-left lines).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("page")
    ap.add_argument("out")
    ap.add_argument("--max", type=int, default=1400)
    a = ap.parse_args()
    d = Path(a.set_dir)
    t = json.loads((d / "truth" / f"{a.page}.json").read_text(encoding="utf-8"))
    img_path = next((d / "pages").glob(f"{a.page}.*"))
    img = Image.open(img_path).convert("RGB")
    dr = ImageDraw.Draw(img)
    for w in t["words"]:
        q = w.get("quad")
        if q:
            pts = [tuple(p) for p in q] if isinstance(q[0], list) else list(zip(q[0::2], q[1::2]))
            dr.polygon(pts, outline=(220, 0, 0))
        else:
            dr.rectangle(w.get("ink", w["box"]), outline=(220, 0, 0))
    for i, ln in enumerate(t["lines"]):
        b = ln["box"]
        dr.rectangle(b, outline=(0, 0, 220))
        x = b[2] - 14 if t["lines"][i].get("direction") == "rtl" else b[0]
        dr.text((x, b[1]), str(i), fill=(0, 140, 0))
    s = a.max / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS)
    img.save(a.out)


if __name__ == "__main__":
    main()
