#!/usr/bin/env python3
"""Window recall and false windows of display window proposers, in torch, on held-out display photographs and on document pages.

    python -m eval.display_windows --set NAME=ROOT [...] --model NAME=CKPT@LONG [...]
        [--docs NAME=DIR[:N] ...] [--thr 0.3 0.4 0.5] --out FILE.json

ROOT is a rd-style root: `pages/<id>.*` and `truth/<id>.json` with `lines[].quad`. A proposer reads the whole photograph (long side LONG,
white padding to a multiple of 32, as the C# detector prepares a page) and returns boxes of the layout class `display`. Kinds of model:

  NAME=CKPT@LONG          one read of the whole photograph at LONG pixels
  NAME=full               the whole photograph as the only window (a floor that says nothing)
  NAME=CKPT@LONG:scan     the refiner's page scan: the whole picture and the half-size tiles of gen.display_scan_crops, each at LONG pixels
                          (the windows every crop reports, merged when they overlap by half of the smaller one)

A truth readout (one truth line) is *covered* when at least 0.8 of its box lies inside a proposed window grown by `--margin` (the refiner
cuts its crop with a margin around the window; 0.15 by default), and *strictly covered* with no margin.
It is *tight* when the window that covers it is at most 6 times the readout's own area, which is what the refiner needs to read it at a
useful size. A proposed window is *false* when no truth line has half of its box inside it (margin included).
On document pages every window is false. Windows are counted per photo and as the share of the photograph's area they cover (the cost of
reading them).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from eval.detect import CLASSES, EXPAND_LAYOUT, layout_boxes, prepare, to_input
from gen.display_scan_crops import tiles
from models.dbnet import DBNetLite

DISPLAY = CLASSES.index("display")
EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def load(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = DBNetLite(ck["config"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


@torch.no_grad()
def display_maps(model, img: Image.Image, box, long_side: int, device: str):
    c = img.crop(tuple(box))
    if c.width < 16 or c.height < 16:
        return None, 1.0
    canvas, s = prepare(c, long_side, bool(getattr(model, "cfg", {}).get("color")))
    out = model(to_input(canvas).to(device), train_heads=False)
    return out["layout"][0, DISPLAY].float().sigmoid().cpu().numpy(), s


def windows_of(model, img: Image.Image, box, long_side: int, thr: float, device: str, maps=None):
    m, s = maps if maps is not None else display_maps(model, img, box, long_side, device)
    if m is None:
        return []
    out = []
    for _, sc, b in layout_boxes(m[None], thr, EXPAND_LAYOUT):
        out.append(([b[0] / s + box[0], b[1] / s + box[1], b[2] / s + box[0], b[3] / s + box[1]], sc))
    return out


def small_overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(1e-9, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def merge(wins: list) -> list:
    kept: list = []
    for b, _ in sorted(wins, key=lambda x: -x[1]):
        if not any(small_overlap(b, k) >= 0.5 for k in kept):
            kept.append(b)
    return kept


def grow(b, m: float, w: int, h: int):
    dx, dy = (b[2] - b[0]) * m, (b[3] - b[1]) * m
    return [max(0, b[0] - dx), max(0, b[1] - dy), min(w, b[2] + dx), min(h, b[3] + dy)]


def inside(line, win) -> float:
    w = min(line[2], win[2]) - max(line[0], win[0])
    h = min(line[3], win[3]) - max(line[1], win[1])
    a = max(1e-9, (line[2] - line[0]) * (line[3] - line[1]))
    return max(0.0, w) * max(0.0, h) / a


def ga(b) -> float:
    return max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))


def box_of(q) -> list[float]:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]


def find_images(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in EXTS)


class Proposer:
    def __init__(self, spec: str, device: str):
        name, rest = spec.split("=", 1)
        self.full = rest == "full"
        if self.full:  # the whole photograph as the one window: the floor any proposer must beat to say something
            self.name, self.long, self.scan, self.device = name, 0, False, device
            return
        ck, _, tail = rest.partition("@")
        long_s, _, kind = tail.partition(":")
        self.name, self.long, self.scan, self.device = name, int(long_s), kind == "scan", device
        if ck.endswith(".onm"):  # the exported container: fp16-rounded, batch-norm-folded weights, fp32 compute (on the CPU)
            from eval.detect_fp16 import ContainerModel

            self.device = "cpu"
            self.model = ContainerModel(Path(ck))
        else:
            self.model = load(ck, device)

    def propose(self, img: Image.Image, thr: float, cache: dict) -> list:
        """Window boxes in photograph pixels. `cache` keeps the maps of one photograph across thresholds."""
        if self.full:
            return [[0.0, 0.0, float(img.width), float(img.height)]]
        boxes = tiles(*img.size) if self.scan else [(0, 0, img.width, img.height)]
        found = []
        for i, box in enumerate(boxes):
            key = (self.name, i)
            if key not in cache:
                cache[key] = display_maps(self.model, img, box, self.long, self.device)
            found += windows_of(self.model, img, box, self.long, thr, self.device, cache[key])
        return merge(found)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--docs", action="append", default=[], help="NAME=DIR[:N]: document page images (every window is false there)")
    ap.add_argument("--thr", type=float, nargs="+", default=[0.3, 0.4, 0.5])
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--exclude", help="file of photo ids to leave out (near-duplicates of training pictures, eval.overlap_dhash --list)")
    ap.add_argument("--out")
    a = ap.parse_args()
    props = [Proposer(s, a.device) for s in a.model]
    skip = set(Path(a.exclude).read_text().split()) if a.exclude else set()
    res: dict = {}
    missed: dict = {}

    def table(n_cov, n_strict, n_truth, wins, area, n_false, photos, n_tight):
        n = max(1, photos)
        return {
            "readouts": n_truth,
            "covered_pct": round(100 * n_cov / max(1, n_truth), 1),
            "strict_pct": round(100 * n_strict / max(1, n_truth), 1),
            "tight_pct": round(100 * n_tight / max(1, n_truth), 1),
            "windows_per_photo": round(wins / n, 2),
            "false_per_photo": round(n_false / n, 2),
            "area_share_pct": round(100 * area / n, 1),
            "photos": photos,
        }

    for s in a.set:
        name, root = s.split("=", 1)
        root = Path(root)
        files = [f for f in sorted((root / "truth").glob("*.json")) if f.stem not in skip][: a.limit or None]
        acc = {(p.name, t): [0, 0, 0, 0, 0.0, 0, 0, 0] for p in props for t in a.thr}
        for tf in files:
            t = json.loads(tf.read_text())
            pg = next(iter((root / "pages").glob(tf.stem + ".*")), None)
            if pg is None or not t["lines"]:
                continue
            img = Image.open(pg).convert("L")
            w, h = img.size
            gt = [box_of(ln["quad"]) for ln in t["lines"]]
            for p in props:
                cache: dict = {}
                for thr in a.thr:
                    wins = p.propose(img, thr, cache)
                    grown = [grow(b, a.margin, w, h) for b in wins]
                    cov = sum(any(inside(g, x) >= 0.8 for x in grown) for g in gt)
                    for g in gt:
                        if not any(inside(g, x) >= 0.8 for x in grown):
                            missed.setdefault(f"{name}/{p.name}@{thr}", []).append(
                                {
                                    "id": tf.stem,
                                    "readout": [round(v) for v in g],
                                    "size": [w, h],
                                    "windows": [[round(v) for v in x] for x in wins],
                                }
                            )
                    strict = sum(any(inside(g, x) >= 0.8 for x in wins) for g in gt)
                    tight = sum(any(inside(g, x) >= 0.8 and ga(x) <= 6 * ga(g) for x in grown) for g in gt)
                    false = sum(not any(inside(g, x) >= 0.5 for g in gt) for x in grown)
                    area = min(1.0, sum((b[2] - b[0]) * (b[3] - b[1]) for b in wins) / (w * h))
                    r = acc[(p.name, thr)]
                    r[0] += cov
                    r[1] += strict
                    r[2] += len(gt)
                    r[3] += len(wins)
                    r[4] += area
                    r[5] += false
                    r[6] += 1
                    r[7] += tight
        res[name] = {f"{n}@{thr}": table(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]) for (n, thr), r in acc.items()}
        for k, v in res[name].items():
            print(name, k, json.dumps(v), flush=True)
    for d in a.docs:
        name, rest = d.split("=", 1)
        path, _, n = rest.partition(":")
        imgs = find_images(Path(path))
        step = max(1, len(imgs) // int(n or 100))
        imgs = imgs[::step][: int(n or 100)]
        acc = {(p.name, t): [0, 0, 0] for p in props for t in a.thr}
        for pth in imgs:
            img = Image.open(pth).convert("L")
            for p in props:
                cache = {}
                for thr in a.thr:
                    wins = p.propose(img, thr, cache)
                    r = acc[(p.name, thr)]
                    r[0] += len(wins)
                    r[1] += bool(wins)
                    r[2] += 1
        res[name] = {
            f"{n_}@{thr}": {
                "pages": r[2],
                "false_windows_per_page": round(r[0] / max(1, r[2]), 3),
                "pages_with_a_window_pct": round(100 * r[1] / max(1, r[2]), 1),
            }
            for (n_, thr), r in acc.items()
        }
        for k, v in res[name].items():
            print(name, k, json.dumps(v), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
        Path(a.out).with_suffix(".missed.json").write_text(json.dumps(missed))


if __name__ == "__main__":
    main()
