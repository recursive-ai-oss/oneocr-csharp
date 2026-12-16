"""Page-scan recall of display refiner checkpoints, in torch, on held-out display photos: the selection proxy for the C# scan.

    python -m eval.display_scan_sim --set NAME=ROOT [...] --checkpoint NAME=FILE.pt [...] [--device cuda] [--out FILE.json]

ROOT is a rd-style root: `pages/<id>.*` and `truth/<id>.json` with `lines[].quad`. Each photo is read as the engine's page scan
reads it: the
whole picture and square tiles of half its long side (the tile grid of gen.display_scan_crops), every crop scaled to a long side of 512. A
refiner line counts when its mean text probability is at least 0.5 and its centre lies in a display region the same crop reports (layout
class `display`, threshold 0.5); lines are then taken strongest first and a line overlapping a stronger one by half of the smaller area is a
repeat. This follows `DisplayRefiningDetector.ScanPage` without its page gate or the later page stages, so it ranks checkpoints; the real
numbers come from the C# bench.

Recall is at IoU 0.5 over truth lines that cover under a quarter of the picture (readout-sized lines) and, apart, over the
others; extras are
kept lines with no truth line at IoU 0.3, per photo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval.detect import CLASSES, EXPAND_LAYOUT, layout_boxes, match_flags, prepare, text_boxes, to_input
from gen.display_scan_crops import tiles
from models.dbnet import DBNetLite

DISPLAY = CLASSES.index("display")


def load(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = DBNetLite(ck["config"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


@torch.no_grad()
def read_crop(model, img: Image.Image, box, device: str):
    c = img.crop(tuple(box))
    if c.width < 16 or c.height < 16:
        return []
    canvas, s = prepare(c, 512)
    out = model(to_input(canvas).to(device), train_heads=False)
    prob = out["prob"][0, 0].float().sigmoid().cpu().numpy()
    layout = out["layout"][0].float().sigmoid().cpu().numpy()
    tb, ts = text_boxes(prob, 0.3, 0.4)
    regions = [b for c_, sc, b in layout_boxes(layout, 0.5, EXPAND_LAYOUT) if c_ == DISPLAY]
    kept = []
    for b, sc in zip(tb, ts, strict=True):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if sc >= 0.5 and any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regions):
            kept.append(([b[0] / s + box[0], b[1] / s + box[1], b[2] / s + box[0], b[3] / s + box[1]], float(sc)))
    return kept


def overlap_small(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(1e-9, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def scan(model, img: Image.Image, device: str) -> list[list[float]]:
    found = []
    for box in tiles(*img.size):
        found += read_crop(model, img, box, device)
    found.sort(key=lambda x: -x[1])
    kept: list[list[float]] = []
    for b, _ in found:
        if not any(overlap_small(b, k) >= 0.5 for k in kept):
            kept.append(b)
    return kept[:16] if len(kept) <= 16 else []  # the engine keeps nothing from a scan that finds more than 16


def box_of(q) -> list[float]:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    models = {n: load(p, a.device) for n, p in (c.split("=", 1) for c in a.checkpoint)}
    res: dict = {}
    for s in a.set:
        name, root = s.split("=", 1)
        root = Path(root)
        agg = {n: {"small": [0, 0], "large": [0, 0], "extra": 0, "photos": 0} for n in models}
        files = sorted((root / "truth").glob("*.json"))[: a.limit or None]
        for tf in files:
            t = json.loads(tf.read_text())
            pg = next(iter((root / "pages").glob(tf.stem + ".*")), None)
            if pg is None or not t["lines"]:
                continue
            img = Image.open(pg).convert("L")
            w, h = img.size
            gt = np.array([box_of(ln["quad"]) for ln in t["lines"]], np.float32)
            small = np.array([(g[2] - g[0]) * (g[3] - g[1]) < 0.25 * w * h for g in gt])
            for n, m in models.items():
                pred = np.array(scan(m, img, a.device), np.float32).reshape(-1, 4)
                pm, found = match_flags(pred, gt)
                r = agg[n]
                r["small"][0] += int(found[small].sum())
                r["small"][1] += int(small.sum())
                r["large"][0] += int(found[~small].sum())
                r["large"][1] += int((~small).sum())
                r["extra"] += int((~pm).sum())
                r["photos"] += 1
        res[name] = {
            n: {"readout_recall": round(100 * r["small"][0] / max(1, r["small"][1]), 1), "readout_lines": r["small"][1],
                "large_recall": round(100 * r["large"][0] / max(1, r["large"][1]), 1), "large_lines": r["large"][1],
                "extra_per_photo": round(r["extra"] / max(1, r["photos"]), 2), "photos": r["photos"]}
            for n, r in agg.items()
        }  # fmt: skip
        print(name, json.dumps(res[name]), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
