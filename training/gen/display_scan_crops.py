#!/usr/bin/env python3
"""Cuts the crops a page scan feeds the display refiner: the whole picture and square tiles of it, each scaled to a long side of 512.

    python3 -m gen.display_scan_crops --out OUT --display NAME=DIR:CAP [...] [--docs pages=DIR:CACHE:CAP | cord=DATASETS:CAP ...]

The runtime scan (detector-v1, "Page scan") reads a photo as one crop of the whole picture and as tiles of half its long side placed
half a tile apart, every crop scaled to 512 pixels on its long side. A refiner trained only on tight display windows has never seen the
picture around a display, where a readout is a few dozen pixels wide and a printed label, a button or a table edge sits beside it. These
crops reproduce that input: the tile grid below is the scan's, and a tile's truth is the photo's truth moved into it.

Photos (`--display`, a scene-layout directory: `<split>/images`, `<split>/truth/<id>.json` with `lines[].quad`, `ignore`, `window`):
per photo the whole picture, up to `--pos` tiles that overlap the display window, and `--neg` tiles that do not touch it (these teach the
refiner that most of a picture is not a display). A tile keeps the window when at least 0.2 of the window is inside it; a tile that shows
a smaller sliver of the window is dropped, since neither answer is right for it. A line stays when at least 0.6 of its box is inside the
tile; a line that is cut by the border becomes an ignore box.

Documents (`--docs`): whole pages and tiles with their text lines and no display window, the pictures on which the scan must stay quiet
(pages that pass its gate: receipts, forms, short documents). CORD rows outside its annotated band become ignore boxes.

Nothing is read off an image: truth is each source's own, moved by the crop's offset and scale.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

from PIL import Image

LONG = 512
LEVELS = (1.0, 0.5)  # the scan's tile sizes as fractions of the long side
STRIDE = 0.5  # tiles start this fraction of a tile apart


MODE = "RGB" if os.environ.get("ONEOCR_COLOR") else "L"  # ONEOCR_COLOR=1 keeps the pictures in colour (the default writes gray)

def tiles(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """The scan's crop boxes (x0, y0, x1, y1), in the order of DisplayRefiningDetector.ScanPage."""
    long_side = max(width, height)
    out = []
    for level in LEVELS:
        side = round(level * long_side)
        tw, th = min(width, side), min(height, side)
        sx, sy = max(1, round(tw * STRIDE)), max(1, round(th * STRIDE))
        y = 0
        while True:
            y0 = min(y, height - th)
            x = 0
            while True:
                x0 = min(x, width - tw)
                out.append((x0, y0, x0 + tw, y0 + th))
                if x0 + tw >= width:
                    break
                x += sx
            if y0 + th >= height:
                break
            y += sy
    return out


def inter(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def cut(img: Image.Image, box, lines, ignore, window):
    """One crop and its truth; None when the crop is too small or shows only a sliver of the window."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw < 16 or bh < 16:
        return None
    s = LONG / max(bw, bh)
    cw, ch = max(16, round(bw * s)), max(16, round(bh * s))
    sx, sy = cw / bw, ch / bh
    win = None
    if window is not None:
        wa = (window[2] - window[0]) * (window[3] - window[1])
        vis = inter(box, window) / wa if wa > 0 else 0.0
        if 0.0 < vis < 0.2:
            return None
        if vis >= 0.2:
            win = [max(window[0], box[0]), max(window[1], box[1]), min(window[2], box[2]), min(window[3], box[3])]
            win = [(win[0] - box[0]) * sx, (win[1] - box[1]) * sy, (win[2] - box[0]) * sx, (win[3] - box[1]) * sy]
    out_lines, out_ign = [], []
    for ln in lines:
        xs, ys = [p[0] for p in ln], [p[1] for p in ln]
        bb = (min(xs), min(ys), max(xs), max(ys))
        area = (bb[2] - bb[0]) * (bb[3] - bb[1])
        if area <= 0:
            continue
        frac = inter(box, bb) / area
        if frac >= 0.6:
            out_lines.append({"quad": [[(px - box[0]) * sx, (py - box[1]) * sy] for px, py in ln]})
        elif frac > 0.02:
            out_ign.append([(max(bb[0], box[0]) - box[0]) * sx, (max(bb[1], box[1]) - box[1]) * sy,
                            (min(bb[2], box[2]) - box[0]) * sx, (min(bb[3], box[3]) - box[1]) * sy])  # fmt: skip
    for b in ignore:
        if inter(box, b) > 0:
            out_ign.append([(max(b[0], box[0]) - box[0]) * sx, (max(b[1], box[1]) - box[1]) * sy,
                            (min(b[2], box[2]) - box[0]) * sx, (min(b[3], box[3]) - box[1]) * sy])  # fmt: skip
    if win is not None and not out_lines:
        return None  # a window with no readable line left in it is not a positive
    im = img.crop(box).resize((cw, ch), Image.LANCZOS)
    return im, {"lines": out_lines, "ignore": out_ign, "window": win}


def emit(out: Path, split: str, pid: str, im: Image.Image, truth: dict, source: str) -> None:
    pid = pid.replace("/", "_")
    (out / split / "images").mkdir(parents=True, exist_ok=True)
    (out / split / "truth").mkdir(parents=True, exist_ok=True)
    im.convert(MODE).save(out / split / "images" / f"{pid}.jpg", quality=95)
    (out / split / "truth" / f"{pid}.json").write_text(json.dumps({"id": pid, "image": f"{pid}.jpg", "source": source, **truth}))


def rng_for(seed: int, key: str) -> random.Random:
    return random.Random(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest())


def photo_records(root: Path, split: str):
    for tf in sorted((root / split / "truth").glob("*.json")):
        t = json.loads(tf.read_text())
        if not t.get("lines") or "window" not in t:
            continue
        p = root / split / "images" / t["image"] if "image" in t else next(iter((root / split / "images").glob(t["id"] + ".*")), None)
        if p is None or not p.exists():
            continue
        yield t["id"], p, [ln["quad"] for ln in t["lines"]], [list(b) for b in t.get("ignore", ())], list(t["window"])


def run_photos(
    out: Path, name: str, root: Path, cap: int, pos: int, neg: int, seed: int, counts: dict, only: set[str] | None = None
) -> None:
    for split, split_cap in (("train", cap), ("val", max(20, cap // 20))):
        recs = list(photo_records(root, split))
        if only is not None:  # a mined list of photos (gen.display_hard_mine): training side only, all of them
            if split != "train":
                continue
            recs = [r for r in recs if r[0] in only]
            split_cap = len(recs)
        rng_for(seed, f"{name}:{split}").shuffle(recs)
        for pid0, path, lines, ign, win in recs[:split_cap]:
            rng = rng_for(seed, f"{name}:{pid0}")
            img = Image.open(path).convert(MODE)
            grid = tiles(*img.size)
            whole = grid[0]
            overlapping = [b for b in grid[1:] if inter(b, win) > 0]
            apart = [b for b in grid[1:] if inter(b, win) == 0]
            rng.shuffle(overlapping)
            rng.shuffle(apart)
            picks = [whole, *overlapping[:pos], *apart[:neg]]
            for k, box in enumerate(picks):
                r = cut(img, box, lines, ign, win)
                if r is None:
                    continue
                emit(out, split, f"{name}-{pid0}-t{k}", r[0], r[1], name)
                counts.setdefault(name, {}).setdefault(split, 0)
                counts[name][split] += 1


def doc_records(kind: str, spec: str, split: str):
    """(id, image path, lines as quads, ignore boxes) of a document source."""
    from train.detect_data import load_cord_records, load_page_records

    parts = spec.split(":")
    if kind == "pages":
        recs = load_page_records(Path(parts[0]), split, Path(parts[1].format(split=split)) if parts[1] else None)
        recs = [r for r in recs if not r.get("has_display")]
    else:
        recs = load_cord_records(Path(parts[0]), split)
    for r in recs:
        quads = [[[ln[i], ln[i + 1]] for i in range(0, 8, 2)] for ln in r["lines"] if len(ln) == 8]
        ign = [list(b) for b in r.get("ignore", ())]
        if r.get("text_band"):  # CORD annotates only a band of rows
            b0, b1 = r["text_band"]
            w = Image.open(r["path"]).size[0]
            ign += [[0.0, 0.0, float(w), float(b0)], [0.0, float(b1), float(w), 1e6]]
        yield r["id"], Path(r["path"]), quads, ign


def run_docs(out: Path, name: str, kind: str, spec: str, cap: int, per: int, seed: int, counts: dict) -> None:
    for split, split_cap in (("train", cap), ("val", max(20, cap // 20))):
        recs = list(doc_records(kind, spec, split))
        rng_for(seed, f"{name}:{split}").shuffle(recs)
        for pid0, path, lines, ign in recs[:split_cap]:
            rng = rng_for(seed, f"{name}:{pid0}")
            img = Image.open(path).convert(MODE)
            grid = tiles(*img.size)
            picks = [grid[0], *rng.sample(grid[1:], min(per, len(grid) - 1))]
            for k, box in enumerate(picks):
                r = cut(img, box, lines, ign, None)
                if r is None:
                    continue
                emit(out, split, f"{name}-{pid0}-t{k}", r[0], r[1], name)
                counts.setdefault(name, {}).setdefault(split, 0)
                counts[name][split] += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--display", nargs="*", default=[], help="NAME=DIR:CAP, a scene-layout photo directory")
    ap.add_argument("--docs", nargs="*", default=[], help="pages=DIR:CACHE:CAP or cord=DATASETS:CAP (NAME defaults to the kind)")
    ap.add_argument("--pos", type=int, default=2, help="tiles overlapping the window per photo")
    ap.add_argument("--neg", type=int, default=1, help="tiles away from the window per photo")
    ap.add_argument("--only", help="JSON {NAME: [photo ids]}: cut only these photos of the named source (all of them, training side)")
    ap.add_argument("--doc-tiles", type=int, default=2)
    ap.add_argument("--seed", type=int, default=199)
    a = ap.parse_args()
    out = Path(a.out)
    counts: dict = {}
    only = json.loads(Path(a.only).read_text()) if a.only else None
    for spec in a.display:
        name, _, rest = spec.partition("=")
        d, _, c = rest.rpartition(":")
        run_photos(out, name, Path(d), int(c), a.pos, a.neg, a.seed, counts, set(only[name]) if only is not None else None)
    for spec in a.docs:
        name, _, rest = spec.partition("=")
        spec2, _, c = rest.rpartition(":")
        kind = name.split("-")[0]
        run_docs(out, name, kind, spec2, int(c), a.doc_tiles, a.seed, counts)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pool.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
