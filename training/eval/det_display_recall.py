"""Text-line detection recall and extra boxes of detector checkpoints on display photos and panels, scored against the truth quads.

    uv run python -m eval.det_display_recall --set NAME=DIR [--set ...] --checkpoint NAME=FILE.pt [--checkpoint ...] [--out FILE.json]

DIR is a display set root (`truth/<id>.json` with `lines` quads, photos in `pages/` or `images/`, or one level of such sets below it). The checkpoint
is read as the trainer reads it (stride-2 text map, text threshold 0.3, expand 0.4, the bundled post-processing without its page rules). Reported
per set: truth lines, recall at IoU 0.5 (greedy one-to-one), the same for upright lines only (a box taller than wide holding two or more characters
is a turned panel), and predicted boxes without a truth partner per photo (printed labels and icons count, as the truth lists displays only).
Evaluation only: never a selection signal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval.detect import eval_boxes, match_flags, raw_maps, text_boxes
from eval.seg7_crops import find_sets, photo_of
from models.dbnet import DBNetLite


def load(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = DBNetLite(ck["config"])
    m.load_state_dict(ck["model"])
    return m.to("cuda").eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--expand", type=float, default=0.4)
    ap.add_argument("--out")
    a = ap.parse_args()
    items = []  # (set name, photo path, truth boxes, upright flags)
    for s in a.set:
        name, d = s.split("=", 1)
        for sub in find_sets(Path(d)):
            for tp in sorted((sub / "truth").glob("*.json")):
                t = json.loads(tp.read_text(encoding="utf-8"))
                photo = photo_of(sub, t["id"])
                if photo is None or not t["lines"]:
                    continue
                quads = [sum(([p[0], p[1]] for p in ln["quad"]), []) for ln in t["lines"]]
                up = [not ((max(q[1::2]) - min(q[1::2])) > (max(q[0::2]) - min(q[0::2])) and len(ln.get("text") or ln.get("digits") or "") >= 2) for q, ln in zip(quads, t["lines"], strict=True)]
                items.append((name, photo, eval_boxes(quads), np.array(up)))
    res: dict = {}
    for cname, path in (c.split("=", 1) for c in a.checkpoint):
        model = load(path)
        agg: dict[str, dict] = {}
        for name, photo, gt, up in items:
            with Image.open(photo) as im:
                m = raw_maps(model, im.convert("RGB"))
            pred = text_boxes(m["prob"], a.thr, a.expand)[0] / m["scale"]
            mp, mg = match_flags(pred, gt)
            r = agg.setdefault(name, {"photos": 0, "truth": 0, "found": 0, "upright": 0, "upright_found": 0, "extra": 0})
            r["photos"] += 1
            r["truth"] += len(gt)
            r["found"] += int(mg.sum())
            r["upright"] += int(up.sum())
            r["upright_found"] += int((mg & up).sum())
            r["extra"] += int((~mp).sum())
        for r in agg.values():
            r["recall"] = round(100 * r["found"] / max(1, r["truth"]), 1)
            r["recall_upright"] = round(100 * r["upright_found"] / max(1, r["upright"]), 1)
            r["extra_per_photo"] = round(r["extra"] / max(1, r["photos"]), 2)
        res[cname] = agg
        print(json.dumps({cname: agg}), flush=True)
        del model
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
