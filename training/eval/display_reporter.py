#!/usr/bin/env python3
"""Reporter photographs (evaluation only) read with the all-photograph models, with or without the tile re-read and recognizer filter.

    python -m eval.display_reporter --reporter DIR --finder CKPT@512 --refiner CKPT --recognizer CKPT [--tiles 600] [--tau 0.95]

DIR has `img/<name>.*` and `truth/<name>.txt` (the values of the photograph, whitespace separated). A value counts as read when some line of the
reading, squashed as in `eval.display_pool_read`, equals it. These photographs are never part of a training fold; the models here are the ones
that trained on every pool photograph, which is allowed for them and for nothing else.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from eval import display_pool_oof
from eval.det_refiner import crop_box
from eval.display_pool_oof import MARGIN, load_refiner, merge_lines, read_lines
from eval.display_pool_read import squash
from eval.display_pool_read_folds import Reader
from eval.display_pool_tilefilter import iou
from eval.display_windows import Proposer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reporter", required=True)
    ap.add_argument("--finder", required=True)
    ap.add_argument("--refiner", required=True)
    ap.add_argument("--recognizer", required=True)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--expand", type=float, default=0.6)
    ap.add_argument("--tiles", type=float, default=0.0)
    ap.add_argument("--tau", type=float, nargs="+", default=[0.95])
    ap.add_argument("--min-digits", type=int, default=1)
    a = ap.parse_args()
    display_pool_oof.EXPAND = a.expand
    finder = Proposer("rep=" + a.finder, "cuda")
    refiner, dev = load_refiner(a.refiner)
    rd = Reader(a.recognizer, 0.5, 0.25)
    rep = Path(a.reporter)
    tot = {"base": 0}
    tot.update({f"tiles+tau{t}": 0 for t in a.tau})
    values, extras = 0, {f"tiles+tau{t}": 0 for t in a.tau}
    for tf in sorted((rep / "truth").glob("*.txt")):
        want = [squash(v) for v in tf.read_text().split() if v]
        img = Image.open(next(iter((rep / "img").glob(tf.stem + ".*")))).convert("L")
        wins = finder.propose(img, a.thr, {})
        values += len(want)
        boxes = [crop_box(b, img.size, MARGIN) for b in wins]
        display_pool_oof.TILE_MIN = 0.0
        base = [read_lines(refiner, img, b, dev) for b in boxes]
        base_l = merge_lines(np.concatenate(base)) if base else np.zeros((0, 4), np.float32)
        got = {squash(t) for t, _ in rd.read(img, base_l.tolist())}
        tot["base"] += sum(v in got for v in want)
        if a.tiles:
            display_pool_oof.TILE_MIN = a.tiles
            tl = [read_lines(refiner, img, b, dev) for b in boxes]
            tile_l = merge_lines(np.concatenate(tl)) if tl else np.zeros((0, 4), np.float32)
            extra = [b for b in tile_l.tolist() if not any(iou(b, x) >= 0.5 for x in base_l.tolist())]
            reads = rd.read(img, extra) if extra else []
            for t in a.tau:
                keep = [e for e, (txt, c) in zip(extra, reads, strict=True) if c >= t and sum(ch.isdigit() for ch in txt) >= a.min_digits]
                lines = merge_lines(np.concatenate([base_l, np.array(keep, np.float32).reshape(-1, 4)])) if keep else base_l
                g2 = {squash(x) for x, _ in rd.read(img, lines.tolist())}
                tot[f"tiles+tau{t}"] += sum(v in g2 for v in want)
                extras[f"tiles+tau{t}"] += len(keep)
    print(json.dumps({"values": values, **tot, "added_lines": extras}))


if __name__ == "__main__":
    main()
