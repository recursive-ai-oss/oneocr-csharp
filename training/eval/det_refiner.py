"""Display recall inside display windows: refiner checkpoints against the page detector on the same crops.

    uv run python -m eval.det_refiner --set NAME=DIR [...] --main FILE.pt --refiner NAME=FILE.pt [...] [--long 512] --out FILE.json

Per photo of a display set (truth `lines` quads and `window` box), recall at IoU 0.5 of the truth lines (greedy one-to-one) and
boxes without a partner per photo, for:
  whole     the page detector on the whole photo (what ships today)
  truth     inside the truth window grown by --margin, resized to --long: the page detector (at --long and at its own
            --main-long) and each refiner on the same crop; only truth lines centred in the crop count. The ceiling of a refiner
            that is handed a perfect window.
  detected  inside the windows the page detector finds itself (its `display` layout class, threshold --lay-thr), cropped the same
            way and read by each refiner; every truth line of the photo counts, so a missed window costs recall. `main+` adds the
            page detector's whole-photo boxes to the refiner's.
`windows_found` is the share of truth windows overlapped (IoU >= 0.3) by a detected one. An eval set is information, not a selector.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from eval.det_display_recall import load
from eval.detect import CLASSES, eval_boxes, infer, iou_matrix, match_flags, raw_maps, text_boxes
from eval.seg7_crops import find_sets, photo_of

DISPLAY = CLASSES.index("display")


def read(model, img: Image.Image, long_side: int) -> np.ndarray:
    m = raw_maps(model, img, long_side=long_side)
    return text_boxes(m["prob"], 0.3, 0.4)[0] / m["scale"]


def crop_box(win, size, margin):
    x0, y0, x1, y1 = win
    w, h = x1 - x0, y1 - y0
    return [
        max(0, round(x0 - margin * w)),
        max(0, round(y0 - margin * h)),
        min(size[0], round(x1 + margin * w)),
        min(size[1], round(y1 + margin * h)),
    ]


def read_crop(model, img, box, long_side):
    c = img.crop(tuple(box))
    if c.width < 16 or c.height < 16:
        return np.zeros((0, 4), np.float32)
    pred = read(model, c, long_side)
    return pred + np.array([box[0], box[1], box[0], box[1]], np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--main", required=True)
    ap.add_argument("--refiner", action="append", required=True)
    ap.add_argument("--long", type=int, default=512)
    ap.add_argument("--main-long", type=int, default=1024, help="long side for the page detector on the same crops (its own working size)")
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--lay-thr", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main_m = load(a.main)
    refs = {n: load(p) for n, p in (r.split("=", 1) for r in a.refiner)}
    res: dict = {}
    for s in a.set:
        name, d = s.split("=", 1)
        agg: dict = {}

        def add(key, found, truth, extra, photos=1, agg=agg):
            r = agg.setdefault(key, {"truth": 0, "found": 0, "extra": 0, "photos": 0})
            r["truth"] += truth
            r["found"] += found
            r["extra"] += extra
            r["photos"] += photos

        for sub in find_sets(Path(d)):
            for tp in sorted((sub / "truth").glob("*.json")):
                t = json.loads(tp.read_text(encoding="utf-8"))
                photo = photo_of(sub, t["id"])
                if photo is None or not t["lines"]:
                    continue
                gt = eval_boxes([sum(([p[0], p[1]] for p in ln["quad"]), []) for ln in t["lines"]])
                img = Image.open(photo).convert("RGB")
                win = t.get("window") or [gt[:, 0].min(), gt[:, 1].min(), gt[:, 2].max(), gt[:, 3].max()]
                m = raw_maps(main_m, img)
                whole = text_boxes(m["prob"], 0.3, 0.4)[0] / m["scale"]
                mp, mg = match_flags(whole, gt)
                add("whole", int(mg.sum()), len(gt), int((~mp).sum()))
                box = crop_box(win, img.size, a.margin)
                cen = np.stack([(gt[:, 0] + gt[:, 2]) / 2, (gt[:, 1] + gt[:, 3]) / 2], 1)
                inside = (cen[:, 0] >= box[0]) & (cen[:, 0] <= box[2]) & (cen[:, 1] >= box[1]) & (cen[:, 1] <= box[3])
                gti = gt[inside]
                for key, mod, ls in (
                    ("truth:main", main_m, a.long),
                    ("truth:main@main-long", main_m, a.main_long),
                    *((f"truth:{n}", r, a.long) for n, r in refs.items()),
                ):
                    pred = read_crop(mod, img, box, ls)
                    mp, mg = match_flags(pred, gti)
                    add(key, int(mg.sum()), len(gti), int((~mp).sum()))
                dec = infer(main_m, img, lay_thr=a.lay_thr, snap=False)
                dwin = [b for c, sc, b in dec["layout"] if c == DISPLAY]
                tw = np.array([win], np.float32)
                found = bool(len(dwin) and iou_matrix(np.array(dwin, np.float32), tw).max() >= 0.3)
                add("windows_found", int(found), 1, 0)
                for n, r in refs.items():
                    preds = [read_crop(r, img, crop_box(b, img.size, a.margin), a.long) for b in dwin]
                    pred = np.concatenate(preds) if preds else np.zeros((0, 4), np.float32)
                    mp, mg = match_flags(pred, gt)
                    add(f"detected:{n}", int(mg.sum()), len(gt), int((~mp).sum()))
                    both = np.concatenate([pred, whole])
                    mp, mg = match_flags(both, gt)
                    add(f"detected:main+{n}", int(mg.sum()), len(gt), int((~mp).sum()))
        for r in agg.values():
            r["recall"] = round(100 * r["found"] / max(1, r["truth"]), 1)
            r["extra_per_photo"] = round(r["extra"] / max(1, r["photos"]), 2)
        res[name] = agg
        print(name, {k: (v["recall"], v["extra_per_photo"]) for k, v in agg.items()}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
