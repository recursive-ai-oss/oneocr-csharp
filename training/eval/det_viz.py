"""Draws truth quads (green) and detector boxes (red) on a few photos of a display set, to look at what a recall table counts.

uv run python -m eval.det_viz --set DIR --checkpoint FILE.pt --out DIR [--n 4] [--pick SUBSTRING]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from eval.det_display_recall import load
from eval.detect import raw_maps, text_boxes
from eval.seg7_crops import find_sets, photo_of


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--pick", default="")
    a = ap.parse_args()
    model = load(a.checkpoint)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    k = 0
    for sub in find_sets(Path(a.set)):
        for tp in sorted((sub / "truth").glob("*.json")):
            if a.pick not in tp.stem:
                continue
            t = json.loads(tp.read_text())
            photo = photo_of(sub, t["id"])
            if photo is None:
                continue
            im = Image.open(photo).convert("RGB")
            m = raw_maps(model, im)
            pred = text_boxes(m["prob"], 0.3, 0.4)[0] / m["scale"]
            d = ImageDraw.Draw(im)
            for ln in t["lines"]:
                d.polygon([tuple(p) for p in ln["quad"]], outline=(0, 255, 0), width=3)
            for b in pred:
                d.rectangle([float(v) for v in b[:4]], outline=(255, 0, 0), width=1)
            im.thumbnail((900, 900))
            im.save(out / f"{tp.stem[:60]}.jpg")
            k += 1
            if k >= a.n:
                return


if __name__ == "__main__":
    main()
