"""Looks at scenes: renders a few per category with their truth quads, window and ignore boxes drawn.

    uv run python -m gen.seg7_sheet --split train --out DIR [--per 2] [--seed 1]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image, ImageDraw

from gen import seg7_scene as sc


def overlay(r: dict) -> Image.Image:
    im = Image.fromarray(r["image"])
    d = ImageDraw.Draw(im)
    d.polygon([tuple(p) for p in r["window_quad"]], outline=(0, 160, 255))
    for b in r["ignore"]:
        d.rectangle(b, outline=(255, 160, 0))
    for ln in r["lines"]:
        col = (255, 0, 255) if ln["role"] == "readout" else (0, 200, 0)
        d.polygon([tuple(p) for p in ln["quad"]], outline=col)
        d.text((ln["quad"][0][0], max(0, ln["quad"][0][1] - 11)), ln["text"], fill=col)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    for cat in sc.CATEGORIES:
        for k in range(a.per):
            r = sc.make_scene(a.seed, k, a.split, cat)
            im = overlay(r)
            im.thumbnail((900, 900))
            im.save(out / f"{cat}-{k}.jpg", quality=88)
            print(cat, k, r["style"], r["size"], [(ln["role"], ln["text"]) for ln in r["lines"]], flush=True)
            n += 1
    print(f"{n} scenes in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
