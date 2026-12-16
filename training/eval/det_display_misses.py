"""Why display truth lines are not found: no detection near them, a box that overlaps but fits badly (merged with a neighbour, split, too loose),
or found. For each truth line the best IoU of any predicted box is taken; lines under 0.5 are split by whether a box covers its centre.

    uv run python -m eval.det_display_misses --set NAME=DIR [--set ...] --checkpoint FILE.pt [--thr 0.3]

Reported per set: lines, found (IoU >= 0.5), covered-but-misfit (centre inside a box, best IoU < 0.5; split into box much larger than the line
(merged) and others), nothing near. Evaluation only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval.det_display_recall import load
from eval.detect import eval_boxes, iou_matrix, raw_maps, text_boxes
from eval.seg7_crops import find_sets, photo_of


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--expand", type=float, default=0.4)
    a = ap.parse_args()
    model = load(a.checkpoint)
    for s in a.set:
        name, d = s.split("=", 1)
        c = {"lines": 0, "found": 0, "merged": 0, "other_overlap": 0, "none": 0}
        for sub in find_sets(Path(d)):
            for tp in sorted((sub / "truth").glob("*.json")):
                t = json.loads(tp.read_text(encoding="utf-8"))
                photo = photo_of(sub, t["id"])
                if photo is None or not t["lines"]:
                    continue
                gt = eval_boxes([sum(([p[0], p[1]] for p in ln["quad"]), []) for ln in t["lines"]])
                with Image.open(photo) as im:
                    m = raw_maps(model, im.convert("RGB"))
                pred = text_boxes(m["prob"], a.thr, a.expand)[0] / m["scale"]
                iou = iou_matrix(gt, pred) if len(pred) else np.zeros((len(gt), 0))
                for i, g in enumerate(gt):
                    c["lines"] += 1
                    best = float(iou[i].max()) if iou.shape[1] else 0.0
                    if best >= 0.5:
                        c["found"] += 1
                        continue
                    cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
                    inside = [p for p in pred if p[0] <= cx <= p[2] and p[1] <= cy <= p[3]]
                    if not inside:
                        c["none"] += 1
                    elif any((p[2] - p[0]) * (p[3] - p[1]) > 2 * (g[2] - g[0]) * (g[3] - g[1]) for p in inside):
                        c["merged"] += 1
                    else:
                        c["other_overlap"] += 1
        print(name, json.dumps(c), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
