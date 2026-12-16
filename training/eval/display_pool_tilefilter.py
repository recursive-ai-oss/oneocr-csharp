#!/usr/bin/env python3
"""Tile re-read of display windows with a recognizer confidence filter, out of fold.

    python -m eval.display_pool_tilefilter --pool POOL --base-dump A.json --tile-dump B.json --fold-recognizer 0=CKPT ... \
        --tau 0.9 0.95 --min-digits 1 [--write-tau 0.95 --write OUT.json] --out TABLE.json

A: the dump of `eval.display_pool_oof` with the refiner reading each window once. B: the same run with `--refiner-tiles` (a big window is also
read in four overlapping tiles). The tile reading finds readouts the single read misses but adds many lines that are not readouts, so every
line that only B has (no line of A overlaps it by IoU >= 0.5) is read by the recognizer of the photograph's fold and kept only when the reading
looks like a readout: confidence >= tau and at least `--min-digits` digits. Per tau and group the table gives line recall and extras per photo
(IoU 0.5, one to one, as the window table) of A plus the kept lines. `--write` stores the dump for one tau for `eval.display_pool_read_folds`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from eval.detect import match_flags
from eval.display_pool_oof import merge_lines
from eval.display_pool_read_folds import Reader


def iou(a, b) -> float:
    ix, iy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--base-dump", required=True)
    ap.add_argument("--tile-dump", required=True)
    ap.add_argument("--fold-recognizer", nargs="+", required=True)
    ap.add_argument("--rname", default="oofref")
    ap.add_argument("--tau", type=float, nargs="+", default=[0.0, 0.8, 0.9, 0.95, 0.98])
    ap.add_argument("--min-digits", type=int, default=1)
    ap.add_argument("--margin-x", type=float, default=0.5)
    ap.add_argument("--margin-y", type=float, default=0.25)
    ap.add_argument("--write-tau", type=float)
    ap.add_argument("--write")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = Path(a.pool)
    meta = json.loads((pool / "folds.json").read_text())
    base = json.loads(Path(a.base_dump).read_text())
    tile = json.loads(Path(a.tile_dump).read_text())
    readers = {int(f): Reader(p, a.margin_x, a.margin_y) for f, p in (s.split("=", 1) for s in a.fold_recognizer)}
    acc: dict = {}
    written: dict = {}
    for pid, d in base.items():
        fold = d["fold"]
        if fold not in readers:
            continue
        t = json.loads((pool / "truth" / f"{pid}.json").read_text())
        gtb = np.array(d["truth"], np.float32).reshape(-1, 4)
        a_lines = np.array(d["lines"][a.rname], np.float32).reshape(-1, 4)
        b_lines = np.array(tile.get(pid, {"lines": {a.rname: []}})["lines"][a.rname], np.float32).reshape(-1, 4)
        extra = [b for b in b_lines.tolist() if not any(iou(b, x) >= 0.5 for x in a_lines.tolist())]
        reads = []
        if extra:
            img = Image.open(pool / "pages" / t["image"]).convert("L")
            reads = readers[fold].read(img, extra)
        m = meta["photos"][pid]
        keys = ("ALL", f"source:{m['source']}", f"pool:{m['pool']}")
        for tau in [None, *a.tau]:
            keep = [] if tau is None else [
                e for e, (txt, conf) in zip(extra, reads, strict=True) if conf >= tau and sum(c.isdigit() for c in txt) >= a.min_digits
            ]
            lines = a_lines if not keep else merge_lines(np.concatenate([a_lines, np.array(keep, np.float32)]))
            mp, mg = match_flags(lines, gtb)
            for k in keys:
                v = acc.setdefault((tau, k), dict(photos=0, truth=0, found=0, extras=0, cand=0))
                v["photos"] += 1
                v["truth"] += len(gtb)
                v["found"] += int(mg.sum())
                v["extras"] += int((~mp).sum())
                v["cand"] += len(keep)
            if tau == a.write_tau:
                written[pid] = {**d, "lines": {a.rname: [[round(float(x), 1) for x in r] for r in lines.tolist()]}}
    res = {}
    for (tau, k), v in sorted(acc.items(), key=lambda kv: (-1 if kv[0][0] is None else kv[0][0], kv[0][1])):
        n = max(1, v["photos"])
        res[f"tau={tau}|{k}"] = {
            "photos": v["photos"], "line_recall_pct": round(100 * v["found"] / max(1, v["truth"]), 1),
            "extras_per_photo": round(v["extras"] / n, 2), "added_per_photo": round(v["cand"] / n, 2),
        }  # fmt: skip
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.write:
        Path(a.write).write_text(json.dumps(written), encoding="utf-8")
    for k, v in res.items():
        if k.split("|")[1] in ("ALL", "pool:eval2", "source:wikimedia_commons"):
            print(k, json.dumps(v))


if __name__ == "__main__":
    main()
