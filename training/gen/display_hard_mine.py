#!/usr/bin/env python3
"""Finds the scan crops a display refiner still misses a readout on, so that a later run can draw them more often.

    python3 -m gen.display_hard_mine --scan DIR [DIR ...] --checkpoint FILE.pt --out hard.json [--device cpu] [--limit N]

DIR is a scan-crop directory (`gen.display_scan_crops`: `train/images`, `train/truth` with `lines[].quad`, `ignore`, `window`).
Every crop is
read by the checkpoint the way the page scan reads it (long side 512, text threshold 0.3, expand 0.4). Only readout-sized lines
count: a truth
line whose box covers a quarter or more of the crop is a close-up of the whole display, and a refiner finds those already (the misses
that remain there are in later stages). A crop is hard when at least one counted line has no box at IoU 0.5.

The result lists, per crop, the photo it was cut from, the missed lines, and tags that say what kind of readout it was: `strip`
(aspect >= 5,
the digit rows of drum counters), `tall` (a turned readout), `small` (box height under 4% of the crop's long side), `faint` (5th-to-95th
percentile grey range of the box under 60) and `labelled` (the crop holds other text lines beside the readout: printed labels, units).
Nothing is read off an image beyond that arithmetic: truth is each source's own box labels.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval.detect import match_flags, prepare, text_boxes, to_input
from models.dbnet import DBNetLite


def load(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = DBNetLite(ck["config"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


@torch.no_grad()
def read(model, img: Image.Image, device: str) -> np.ndarray:
    canvas, s = prepare(img, 512)
    out = model(to_input(canvas).to(device), train_heads=False)
    prob = out["prob"][0, 0].float().sigmoid().cpu().numpy()
    return text_boxes(prob, 0.3, 0.4)[0] / s


def box_of(quad) -> list[float]:
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    return [min(xs), min(ys), max(xs), max(ys)]


def tags_of(box: list[float], size: tuple[int, int], gray: np.ndarray, n_lines: int) -> list[str]:
    w, h = box[2] - box[0], box[3] - box[1]
    out = []
    if w >= 5 * max(1.0, h):
        out.append("strip")
    if h > 1.2 * w:
        out.append("tall")
    if min(w, h) < 0.04 * max(size):
        out.append("small")
    crop = gray[max(0, int(box[1])) : int(box[3]) + 1, max(0, int(box[0])) : int(box[2]) + 1]
    if crop.size and float(np.percentile(crop, 95) - np.percentile(crop, 5)) < 60:
        out.append("faint")
    if n_lines > 1:
        out.append("labelled")
    return out


def photo_of(crop_id: str) -> str:
    """`real-<photo>-t3` -> `<photo>` (the name prefix is the pool's, the suffix the tile number)."""
    return re.sub(r"-t\d+$", "", crop_id.split("-", 1)[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", nargs="+", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-area", type=float, default=0.25, help="truth lines covering at least this share of the crop are not counted")
    a = ap.parse_args()
    torch.set_num_threads(8)
    model = load(a.checkpoint, a.device)
    rows, tally = [], Counter()
    for d in a.scan:
        root = Path(d)
        files = sorted((root / "train" / "truth").glob("*.json"))
        if a.limit:
            files = files[: a.limit]
        for i, tf in enumerate(files):
            t = json.loads(tf.read_text())
            if not t["lines"]:
                continue
            img = Image.open(root / "train" / "images" / t["image"]).convert("L")
            gray = np.asarray(img)
            w, h = img.size
            gt, tg = [], []
            for ln in t["lines"]:
                b = box_of(ln["quad"])
                if (b[2] - b[0]) * (b[3] - b[1]) < a.max_area * w * h:
                    gt.append(b)
                    tg.append(tags_of(b, (w, h), gray, len(t["lines"])))
            if not gt:
                tally[f"{root.name}:only_large"] += 1
                continue
            pred = read(model, img, a.device)
            _, found = match_flags(pred, np.array(gt, np.float32))
            missed = [j for j in range(len(gt)) if not found[j]]
            tally[f"{root.name}:crops"] += 1
            if missed:
                tally[f"{root.name}:hard"] += 1
                for j in missed:
                    for tag in tg[j]:
                        tally[f"{root.name}:miss_{tag}"] += 1
            rows.append({"set": root.name, "id": t["id"], "photo": photo_of(t["id"]), "lines": len(gt), "missed": len(missed),
                         "tags": sorted({x for j in missed for x in tg[j]})})  # fmt: skip
            if i % 500 == 0:
                print(root.name, i, len(files), dict(tally), flush=True)
    Path(a.out).write_text(json.dumps({"checkpoint": a.checkpoint, "tally": dict(tally), "crops": rows}))
    print(json.dumps(dict(tally)))


if __name__ == "__main__":
    main()
