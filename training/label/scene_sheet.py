#!/usr/bin/env python3
"""Contact sheet of assembled scene pictures with their boxes drawn, for looking at before a run (green readout, red ignore, blue window).

python -m label.scene_sheet --scenes DIR --out SHEET.jpg [--n 12] [--seed 1]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    root = Path(a.scenes) / "train"
    files = sorted((root / "truth").glob("*.json"))
    random.Random(a.seed).shuffle(files)
    files = files[: a.n]
    cols = 3
    cw, ch = 640, 427
    sheet = Image.new("RGB", (cols * cw, ((len(files) + cols - 1) // cols) * ch))
    for k, tf in enumerate(files):
        t = json.loads(tf.read_text())
        im = Image.open(root / "images" / t["image"]).convert("RGB")
        d = ImageDraw.Draw(im)
        for ln in t["lines"]:
            d.polygon([tuple(p) for p in ln["quad"]], outline=(0, 255, 0), width=3)
        for b in t["ignore"]:
            d.rectangle(b, outline=(255, 0, 0), width=3)
        if t.get("window"):
            d.rectangle(t["window"], outline=(80, 160, 255), width=3)
        sheet.paste(im.resize((cw, ch)), ((k % cols) * cw, (k // cols) * ch))
    sheet.save(a.out, quality=88)


if __name__ == "__main__":
    main()
