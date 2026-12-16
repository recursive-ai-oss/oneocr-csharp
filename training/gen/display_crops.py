#!/usr/bin/env python3
"""Cuts display-window crops from detector pages, for a refiner that reads only inside a display region.

    python3 -m gen.display_crops --src DIR[:COPIES] ... --out OUT [--long 512] [--seed 199]

Each SRC is a detector page directory (`train|val/images`, `train|val/truth/<id>.json` with `lines`, `window`, `ignore`; the layout
`gen.display_real_pool` writes). For every photo with a window, COPIES crops are written (default 2): the window grown by a margin
(the first copy 15%, later copies 8-28%) with each edge moved by up to 10% of the window side, which is how far a detected window
may be off. The crop is resized so its long side is --long pixels, so readouts reach the detector at one comfortable size whatever the
photo's resolution. Lines are kept when their centre lies inside the crop and are clipped to it; ignore boxes follow. Nothing is read
off an image: truth quads are the sources' own, moved by the crop's offset and scale.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from PIL import Image


def crop_one(img: Image.Image, t: dict, rng: random.Random, copy: int, long_side: int, wide_p: float = 0.0, wide_max: float = 1.2):
    x0, y0, x1, y1 = t["window"]
    w, h = x1 - x0, y1 - y0
    if w < 8 or h < 8:
        return None
    m = 0.15 if copy == 0 else rng.uniform(0.08, 0.28)
    j = 0.0 if copy == 0 else 0.10
    if copy > 0 and rng.random() < wide_p:
        # a finder window that took in the scene around the display: the readout is a small part of the crop
        m, j = rng.uniform(0.3, wide_max), 0.15
    ex = [rng.uniform(-j, j) * s for s in (w, h, w, h)]
    cx0, cy0 = x0 - m * w + ex[0], y0 - m * h + ex[1]
    cx1, cy1 = x1 + m * w + ex[2], y1 + m * h + ex[3]
    cx0, cy0, cx1, cy1 = max(0.0, cx0), max(0.0, cy0), min(float(img.width), cx1), min(float(img.height), cy1)
    if cx1 - cx0 < 16 or cy1 - cy0 < 16:
        return None
    s = long_side / max(cx1 - cx0, cy1 - cy0)
    box = (round(cx0), round(cy0), round(cx1), round(cy1))
    s = long_side / max(box[2] - box[0], box[3] - box[1])
    out = img.crop(box).resize((max(16, round((box[2] - box[0]) * s)), max(16, round((box[3] - box[1]) * s))), Image.LANCZOS)
    cw, ch = out.size
    lines = []
    for ln in t["lines"]:
        q = [[(px - box[0]) * s, (py - box[1]) * s] for px, py in ln["quad"]]
        xs, ys = [p[0] for p in q], [p[1] for p in q]
        if not (0 <= (min(xs) + max(xs)) / 2 <= cw and 0 <= (min(ys) + max(ys)) / 2 <= ch):
            continue
        lines.append({**ln, "quad": [[min(max(px, 0.0), cw), min(max(py, 0.0), ch)] for px, py in q]})
    ign = []
    for b in t.get("ignore", ()):
        bb = [(b[0] - box[0]) * s, (b[1] - box[1]) * s, (b[2] - box[0]) * s, (b[3] - box[1]) * s]
        bb = [max(0.0, bb[0]), max(0.0, bb[1]), min(float(cw), bb[2]), min(float(ch), bb[3])]
        if bb[2] - bb[0] > 2 and bb[3] - bb[1] > 2:
            ign.append(bb)
    return out, {"lines": lines, "ignore": ign, "window": [0.0, 0.0, float(cw), float(ch)], "scale": s, "box": list(box)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True, help="DIR or DIR:COPIES")
    ap.add_argument("--out", required=True)
    ap.add_argument("--long", type=int, default=512)
    ap.add_argument("--seed", type=int, default=199)
    ap.add_argument("--wide-max", type=float, default=1.2, help="largest margin of a wide copy, in window sizes (3 reads a readout in a window ~50 times its area)")
    ap.add_argument("--wide-p", type=float, default=0.0, help="share of the extra copies cut with a margin of 30-120% of the window")
    a = ap.parse_args()
    out = Path(a.out)
    counts: dict = {}
    heights: list[float] = []
    for spec in a.src:
        d, _, c = spec.partition(":")
        copies = int(c or 2)
        root = Path(d)
        for split in ("train", "val"):
            for tf in sorted((root / split / "truth").glob("*.json")):
                t = json.loads(tf.read_text())
                if not t.get("lines") or "window" not in t:
                    continue
                img_p = (
                    root / split / "images" / t["image"]
                    if "image" in t
                    else next(iter((root / split / "images").glob(t["id"] + ".*")), None)
                )
                if img_p is None or not img_p.exists():
                    continue
                img = Image.open(img_p).convert("RGB")
                rng = random.Random(hashlib.sha256(f"{a.seed}:{root.name}:{t['id']}".encode()).hexdigest())
                for k in range(copies):
                    r = crop_one(img, t, rng, k, a.long, a.wide_p, a.wide_max)
                    if r is None:
                        continue
                    im, nt = r
                    if not nt["lines"]:
                        continue
                    pid = f"{t['id']}-c{k}"
                    for ln in nt["lines"]:
                        ys = [p[1] for p in ln["quad"]]
                        heights.append(max(ys) - min(ys))
                    (out / split / "images").mkdir(parents=True, exist_ok=True)
                    (out / split / "truth").mkdir(parents=True, exist_ok=True)
                    im.save(out / split / "images" / f"{pid}.png")
                    (out / split / "truth").joinpath(f"{pid}.json").write_text(
                        json.dumps({"id": pid, "image": f"{pid}.png", "source": t.get("source", root.name), **nt}), encoding="utf-8"
                    )
                    counts.setdefault(root.name, {}).setdefault(split, 0)
                    counts[root.name][split] += 1
    heights.sort()
    q = lambda p: round(heights[int(p * (len(heights) - 1))], 1) if heights else 0  # noqa: E731
    counts["line_height_px"] = {"p10": q(0.1), "p50": q(0.5), "p90": q(0.9)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "pool.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
