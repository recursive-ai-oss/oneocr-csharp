#!/usr/bin/env python3
"""Zoomed-out copies of a display photo root: the same photographs with the scene around the display made larger, for window recall.

    python -m gen.display_far --src ROOT --out ROOT_FAR --scale 0.5 [--seed 7]

Each photograph is shrunk by `--scale` and pasted at a seeded position on a canvas of its original size whose background is a heavily
blurred, stretched copy of the same photograph (so the surround has the picture's own colours and no text). Truth quads move with the
paste. The display therefore covers `scale`^2 of what it did: the small-readout case the held-out slices hold too little of. Nothing
in the truth is changed except by the paste's scale and offset.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageFilter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    n = 0
    for tf in sorted((src / "truth").glob("*.json")):
        pg = next(iter((src / "pages").glob(tf.stem + ".*")), None)
        if pg is None:
            continue
        rng = random.Random(f"{a.seed}-{tf.stem}")
        img = Image.open(pg).convert("RGB")
        w, h = img.size
        bg = img.resize((max(8, w // 40), max(8, h // 40)), Image.BILINEAR).resize((w, h), Image.BICUBIC)
        bg = bg.filter(ImageFilter.GaussianBlur(12))
        sw, sh = max(16, round(w * a.scale)), max(16, round(h * a.scale))
        small = img.resize((sw, sh), Image.LANCZOS)
        ox, oy = rng.randint(0, w - sw), rng.randint(0, h - sh)
        bg.paste(small, (ox, oy))
        bg.save(out / "pages" / f"{tf.stem}.png")
        t = json.loads(tf.read_text())
        for ln in t["lines"]:
            ln["quad"] = [[ox + p[0] * sw / w, oy + p[1] * sh / h] for p in ln["quad"]]
        (out / "truth" / tf.name).write_text(json.dumps(t))
        n += 1
    print(f"{n} photographs -> {out}")


if __name__ == "__main__":
    main()
