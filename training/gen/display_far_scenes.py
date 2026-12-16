#!/usr/bin/env python3
"""Zoomed-out copies of a scene-layout display directory, as training pictures for the window finder.

    python -m gen.display_far_scenes --src DIR --out DIR_FAR [--scale-min 0.3 --scale-max 0.65] [--cap N]

DIR holds `<split>/images` and `<split>/truth/<id>.json` (`lines[].quad`, `ignore`, `window`). Each picture is shrunk by a seeded factor and
pasted on a canvas of the same size whose background is a blurred, stretched copy of the picture itself (the surround keeps the picture's
colours and holds no text). Lines, ignore boxes and the window move with the paste. A finder trained only on photographs that are mostly
display sees too few small displays; this makes them from the same labelled photographs. Windows that shrink under 12 px on a side are
not kept as positives (the picture is dropped).

With `--bg-src DIR[:DIR ...]` (scene-layout directories) the surround is instead a window-free picture from those directories (the pictures of
the truth files that have no window: tiles of device photographs, which hold a table, a wall, a shelf, clutter), cropped and blurred a little, so
a small display sits in real surroundings and not on its own blurred colours.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from PIL import Image, ImageFilter

MODE = "RGB" if os.environ.get("ONEOCR_COLOR") else "L"  # ONEOCR_COLOR=1 keeps the pictures in colour (the default writes gray)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale-min", type=float, default=0.3)
    ap.add_argument("--scale-max", type=float, default=0.65)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--seed", type=int, default=206)
    ap.add_argument("--bg-src", help="scene-layout directories joined with ':' whose window-free pictures are the surround")
    a = ap.parse_args()
    backgrounds: list[Path] = []
    for d in (a.bg_src.split(":") if a.bg_src else []):
        for split in ("train", "val"):
            for tf in sorted((Path(d) / split / "truth").glob("*.json")):
                t = json.loads(tf.read_text())
                p = Path(d) / split / "images" / t.get("image", "")
                if t.get("window") is None and p.is_file():
                    backgrounds.append(p)
    if a.bg_src:
        print("background pictures", len(backgrounds), flush=True)
    src, out = Path(a.src), Path(a.out)
    counts = {}
    for split in ("train", "val"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "truth").mkdir(parents=True, exist_ok=True)
        files = [f for f in sorted((src / split / "truth").glob("*.json"))]
        random.Random(a.seed).shuffle(files)
        n = 0
        for tf in files[: a.cap or None]:
            t = json.loads(tf.read_text())
            if t.get("window") is None:
                continue
            img_path = src / split / "images" / t["image"]
            if not img_path.exists():
                continue
            rng = random.Random(f"{a.seed}-{tf.stem}")
            img = Image.open(img_path).convert(MODE)
            w, h = img.size
            s = rng.uniform(a.scale_min, a.scale_max)
            sw, sh = max(16, round(w * s)), max(16, round(h * s))
            win = t["window"]
            if (win[2] - win[0]) * sw / w < 12 or (win[3] - win[1]) * sh / h < 12:
                continue
            if backgrounds:
                b = Image.open(rng.choice(backgrounds)).convert(MODE)
                f = rng.uniform(0.6, 1.0)
                cw, ch = max(16, round(b.width * f)), max(16, round(b.height * f))
                cx, cy = rng.randint(0, b.width - cw), rng.randint(0, b.height - ch)
                bg = b.crop((cx, cy, cx + cw, cy + ch)).resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 1.5)))
            else:
                bg = (
                    img.resize((max(8, w // 40), max(8, h // 40)), Image.BILINEAR)
                    .resize((w, h), Image.BICUBIC)
                    .filter(ImageFilter.GaussianBlur(10))
                )
            ox, oy = rng.randint(0, w - sw), rng.randint(0, h - sh)
            bg.paste(img.resize((sw, sh), Image.LANCZOS), (ox, oy))
            fx, fy = sw / w, sh / h
            t2 = dict(t)
            t2["lines"] = [{**ln, "quad": [[ox + p[0] * fx, oy + p[1] * fy] for p in ln["quad"]]} for ln in t["lines"]]
            t2["ignore"] = [[ox + b[0] * fx, oy + b[1] * fy, ox + b[2] * fx, oy + b[3] * fy] for b in t.get("ignore", ())]
            t2["window"] = [ox + win[0] * fx, oy + win[1] * fy, ox + win[2] * fx, oy + win[3] * fy]
            name = f"far-{tf.stem}"
            t2["id"], t2["image"] = name, f"{name}.jpg"
            bg.save(out / split / "images" / f"{name}.jpg", quality=92)
            (out / split / "truth" / f"{name}.json").write_text(json.dumps(t2))
            n += 1
        counts[split] = n
    (out / "pool.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
