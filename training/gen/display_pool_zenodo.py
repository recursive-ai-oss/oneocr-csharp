#!/usr/bin/env python3
"""Rebuilds the meter-digit lines of the display pool with the split made on the source crops.

    python3 -m gen.display_pool_zenodo --data ZENODO_DIR --pool POOL [--lines 45000] [--val-lines 2500] [--seed 191]

The data set supplies one labelled digit per image; a line is built by placing crops side by side, so lines drawn at random from one crop
list share crops. A validation line built that way scores memorised crops, not reading. Here every crop file goes wholly to train or to
validation (5%, by a hash of its path), train lines draw only from train crops and validation lines only from validation crops, so the two
line sets have no crop in common. Rows of the pool that came from this source (`src: lcd-digit-crops`) are replaced; everything else in
the pool (generated photographs, real photographs) is left alone. Line construction is gen.display_real.convert_zenodo's: 3-8 digits, a
small random gap, a background of the crops' median grey, resized to the pool's line height; the text is the folder digits, exact by
construction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from gen.seg7 import OUT_H

SRC = "lcd-digit-crops"


def crop_is_val(rel: str) -> bool:
    return int(hashlib.sha256(f"display-pool-crop:{rel}".encode()).hexdigest(), 16) % 20 == 0


def build(files: list[Path], n: int, rng: random.Random, split: str, out_images: Path) -> list[dict]:
    by_digit: dict[str, list[Path]] = {}
    for f in files:
        by_digit.setdefault(f.parent.name, []).append(f)
    rows = []
    for i in range(n):
        k = rng.randint(3, 8)
        digits = [rng.choice("0123456789") for _ in range(k)]
        tiles = [Image.open(rng.choice(by_digit[d])).convert("L") for d in digits]
        h = tiles[0].height
        gap = rng.randint(0, max(1, h // 6))
        bg = int(np.median(np.asarray(tiles[0])))
        canvas = Image.new("L", (sum(t.width for t in tiles) + gap * (k + 1), h), bg)
        x = gap
        for t in tiles:
            canvas.paste(t, (x, 0))
            x += t.width + gap
        canvas = canvas.resize((max(8, round(canvas.width * OUT_H / canvas.height)), OUT_H), Image.BICUBIC)
        lid = f"zen-{split[0]}-{i:06d}"
        canvas.save(out_images / f"{lid}.png")
        text = "".join(digits)
        rows.append({"id": lid, "text": text, "vis": text, "src": SRC, "w": canvas.width, "h": OUT_H, "lang": "seg7", "wheel": False})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the fetched meter-digit directory (has files/<digit>/*.png)")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--lines", type=int, default=38000)
    ap.add_argument("--val-lines", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=191)
    a = ap.parse_args()
    data, pool = Path(a.data), Path(a.pool)
    files = sorted(f for f in (data / "files").rglob("*.png") if f.parent.name.isdigit() and len(f.parent.name) == 1)
    tr = [f for f in files if not crop_is_val(str(f.relative_to(data)))]
    va = [f for f in files if crop_is_val(str(f.relative_to(data)))]
    assert all(any(f.parent.name == str(d) for f in va) for d in range(10)), "validation crops miss a digit"
    rng = random.Random(a.seed)
    for split, fs, n in (("train", tr, a.lines), ("val", va, a.val_lines)):
        d = pool / "recognizer" / split
        lab = d / "labels.jsonl"
        old = [json.loads(x) for x in lab.read_text().splitlines() if x]
        for r in old:
            if r.get("src") == SRC:
                (d / "images" / f"{r['id']}.png").unlink(missing_ok=True)
        keep = [r for r in old if r.get("src") != SRC]
        new = build(fs, n, rng, split, d / "images")
        lab.write_text("".join(json.dumps(r) + "\n" for r in keep + new))
        print(f"{split}: {len(fs)} crops, {len(new)} lines, {len(keep)} other rows kept")
    info = {"crops_train": len(tr), "crops_val": len(va), "split": "per crop file, sha256 of its path % 20 == 0 is validation"}
    (pool / "zenodo-split.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
