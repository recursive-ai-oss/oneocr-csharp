#!/usr/bin/env python3
"""Multi-readout display panels composed from labelled readout crops, with exact truth from the composition.

    python -m gen.display_panels --src DIR[:DIR ...] --out OUT --n 3000 [--seed 11]

Real display photographs of the datasets show one readout each, while a device in a room often shows a large readout beside several small ones
(date, unit, secondary values, a scoreboard's fields), and a reader trained on single readouts finds the big one and skips the rest. A panel here
is a canvas on which 2-6 readout crops, cut from labelled photographs with the labels the datasets ship (or the pool truth), are pasted at
different scales without overlap; each pasted crop's truth box is where it was pasted, so the truth is exact for the composition. Output is the scene layout
(`train|val/{images,truth}`) that `gen.display_crops` cuts windows from.

Each `--src` is a scene-layout directory (`<split>/images`, `<split>/truth`) whose truth holds `lines[].quad`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def box_of(q):
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return min(xs), min(ys), max(xs), max(ys)


def collect(src: Path, split: str) -> list[tuple[Path, tuple[float, float, float, float]]]:
    out = []
    for tf in sorted((src / split / "truth").glob("*.json")):
        t = json.loads(tf.read_text())
        img = src / split / "images" / t.get("image", tf.stem + ".jpg")
        if not img.exists():
            continue
        for ln in t.get("lines", []):
            x0, y0, x1, y1 = box_of(ln["quad"])
            h, w = y1 - y0, x1 - x0
            if h >= 24 and w >= 24 and 0.15 <= w / h <= 12:
                out.append((img, (x0, y0, x1, y1)))
    return out


def crop_of(img_path: Path, box, cache: dict):
    """The crop (readout box plus a margin, clipped at the picture's edge) and the readout's box inside it."""
    if img_path not in cache:
        if len(cache) > 64:
            cache.clear()
        cache[img_path] = Image.open(img_path).convert("RGB")
    im = cache[img_path]
    x0, y0, x1, y1 = box
    m = 0.12 * (y1 - y0)
    c = (max(0, round(x0 - m)), max(0, round(y0 - m)), min(im.width, round(x1 + m)), min(im.height, round(y1 + m)))
    return im.crop(c), (x0 - c[0], y0 - c[1], x1 - c[0], y1 - c[1])


def make_panel(pool, rng: random.Random, cache: dict):
    W, H = rng.randint(560, 1000), rng.randint(340, 640)
    first, first_in = crop_of(*rng.choice(pool), cache)
    border = np.concatenate([np.asarray(first)[0], np.asarray(first)[-1]]).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(border, axis=0)) if rng.random() < 0.6 else tuple(rng.randint(10, 235) for _ in range(3))
    canvas = Image.new("RGB", (W, H), bg)
    k = rng.randint(2, 6)
    base_h = rng.uniform(0.22, 0.5) * H
    placed, lines = [], []
    for i in range(k):
        im, inner = (first, first_in) if i == 0 else crop_of(*rng.choice(pool), cache)
        h = base_h * (1.0 if i == 0 else rng.uniform(0.25, 0.9))
        w = im.width * h / im.height
        if w > 0.62 * W:
            h, w = h * 0.62 * W / w, 0.62 * W
        if h < 16:
            continue
        sx, sy = max(8, round(w)) / im.width, max(8, round(h)) / im.height
        im = im.resize((max(8, round(w)), max(8, round(h))), Image.LANCZOS)
        for _ in range(40):
            x, y = rng.randint(0, max(0, W - im.width)), rng.randint(0, max(0, H - im.height))
            if all(x + im.width + 6 < px or px + pw + 6 < x or y + im.height + 6 < py or py + ph + 6 < y for px, py, pw, ph in placed):
                canvas.paste(im, (x, y))
                placed.append((x, y, im.width, im.height))
                lines.append({"quad": [[x + inner[0] * sx, y + inner[1] * sy], [x + inner[2] * sx, y + inner[1] * sy],
                                       [x + inner[2] * sx, y + inner[3] * sy], [x + inner[0] * sx, y + inner[3] * sy]]})
                break
    if len(lines) < 2:
        return None
    return canvas, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="scene-layout directories joined with ':'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pool = []
    for s in a.src.split(":"):
        for split in ("train", "val"):
            pool += collect(Path(s), split)
    print("readout crops", len(pool), flush=True)
    out = Path(a.out)
    cache: dict = {}
    n = 0
    while n < a.n:
        res = make_panel(pool, rng, cache)
        if res is None:
            continue
        canvas, lines = res
        if rng.random() < 0.5:
            canvas = canvas.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
        split = "val" if rng.random() < a.val else "train"
        pid = f"panel-{a.seed}-{n:06d}"
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "truth").mkdir(parents=True, exist_ok=True)
        canvas.save(out / split / "images" / f"{pid}.jpg", quality=rng.randint(70, 95))
        xs = [v[0] for q in lines for v in q["quad"]]
        ys = [v[1] for q in lines for v in q["quad"]]
        pad = 0.08 * max(max(xs) - min(xs), max(ys) - min(ys))
        win = [max(0, min(xs) - pad), max(0, min(ys) - pad), min(canvas.width, max(xs) + pad), min(canvas.height, max(ys) + pad)]
        (out / split / "truth" / f"{pid}.json").write_text(
            json.dumps({"id": pid, "image": f"{pid}.jpg", "source": "panel", "lines": lines, "ignore": [], "window": win}), encoding="utf-8"
        )
        n += 1
    print("panels", n)


if __name__ == "__main__":
    main()
