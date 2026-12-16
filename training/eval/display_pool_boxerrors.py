#!/usr/bin/env python3
"""Where do the readings of found lines go wrong: the box or the glyphs? Out of fold.

    python -m eval.display_pool_boxerrors --pool POOL --dump DUMP.json --fold-recognizer 0=CKPT ... --out TABLE.json

DUMP is a dump of the out-of-fold window/refiner run (`eval.display_pool_oof --dump`, or the tile-filtered one). For
every truth line with text that the refiner's lines match (IoU 0.5), the fold recognizer reads the found box and the
truth box (same crop rule). A line wrong on the found box and right on the truth box is a box error (the glyphs are
readable, the crop was not); wrong on both is a glyph error. Box errors are split by what is wrong with the box against
the truth box, in units of the truth line's height: a left or right edge cut off (the found box ends inside the truth
box by more than `--edge`), an edge that runs on (outside by more than `--edge`), a box too short or too tall. The table
also reports what a box fix can give at most: the share of all lines with text truth that a perfect box would turn
right, and the same for one-sided fixes.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from eval.display_pool_read import iou, match, squash
from eval.display_pool_read_folds import Reader
from eval.display_windows import grow, inside


def edge_kind(f, t, edge: float) -> str:
    h = max(1.0, t[3] - t[1])
    dl, dr = (f[0] - t[0]) / h, (f[2] - t[2]) / h
    dt, db = (f[1] - t[1]) / h, (f[3] - t[3]) / h
    kinds = []
    if dl > edge:
        kinds.append("left cut")
    if dl < -edge:
        kinds.append("left runs on")
    if dr < -edge:
        kinds.append("right cut")
    if dr > edge:
        kinds.append("right runs on")
    if db - dt < -edge:
        kinds.append("too short")
    if db - dt > edge:
        kinds.append("too tall")
    return " + ".join(kinds) or "within edge tolerance"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--fold-recognizer", nargs="+", required=True)
    ap.add_argument("--lines", default="oofref", help="name of the line set in the dump")
    ap.add_argument("--margin-x", type=float, default=0.5)
    ap.add_argument("--margin-y", type=float, default=0.25)
    ap.add_argument("--edge", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = Path(a.pool)
    dump = json.loads(Path(a.dump).read_text())
    readers = {int(s.split("=")[0]): Reader(s.split("=", 1)[1], a.margin_x, a.margin_y) for s in a.fold_recognizer}
    groups = ["ALL", "pool:eval2", "source:wikimedia_commons"]
    tab: dict = {}

    def add(key: str, kind: str, d: dict, pid: str) -> None:
        for g in ("ALL", f"pool:{pid.split('__')[0]}", f"source:{d['source']}"):
            if g in groups:
                tab.setdefault(g, Counter())[kind] += 1

    examples: list = []
    for pid, d in dump.items():
        fold = d["fold"]
        if fold not in readers:
            continue
        t = json.loads((pool / "truth" / f"{pid}.json").read_text())
        texts = [ln.get("text") for ln in t["lines"]]
        if not any(texts):
            continue
        img = Image.open(pool / "pages" / t["image"]).convert("L")
        truth, found = d["truth"], d["lines"][a.lines]
        mt = match(truth, found)
        idx = [i for i, tx in enumerate(texts) if tx]
        rd = readers[fold]
        on_found = rd.read(img, [found[mt[i]] if i in mt else truth[i] for i in idx])
        on_truth = rd.read(img, [truth[i] for i in idx])
        for k, i in enumerate(idx):
            want = squash(texts[i])
            add("", "lines with text truth", d, pid)
            if i not in mt:
                near = max(range(len(found)), key=lambda j: iou(truth[i], found[j]), default=None)
                v = iou(truth[i], found[near]) if near is not None else 0.0
                add("", "not found", d, pid)
                add("", "  not found: a line overlaps (IoU 0.1-0.5)" if v >= 0.1 else "  not found: no line near", d, pid)
                right_t = squash(on_truth[k][0]) == want
                add("", "  not found, truth box would read right" if right_t else "  not found, truth box reads wrong too", d, pid)
                if v < 0.1:
                    covered = any(inside(truth[i], grow(w, 0.15, *img.size)) >= 0.8 for w in d["windows"])
                    add("", "  no line near: a window covers the readout" if covered else "  no line near: no window", d, pid)
                if v >= 0.1 and squash(rd.read(img, [found[near]])[0][0]) == want:
                    add("", "  not found, but the overlapping line reads right", d, pid)
                continue
            ok_f, ok_t = squash(on_found[k][0]) == want, squash(on_truth[k][0]) == want
            if ok_f:
                add("", "right on the found box", d, pid)
            elif ok_t:
                kind = edge_kind(found[mt[i]], truth[i], a.edge)
                add("", "BOX error (right on the truth box)", d, pid)
                add("", f"  box error: {kind}", d, pid)
                if len(examples) < 40:
                    examples.append(
                        {"id": pid, "truth": texts[i], "read": on_found[k][0], "found": found[mt[i]], "truth_box": truth[i], "kind": kind}
                    )
            else:
                add("", "GLYPH error (wrong on both)", d, pid)
    out = {g: dict(sorted(c.items())) for g, c in tab.items()}
    Path(a.out).write_text(json.dumps({"table": out, "examples": examples}, indent=1), encoding="utf-8")
    for g, c in out.items():
        n = c.get("lines with text truth", 0)
        print(f"## {g}  ({n} lines with text truth)")
        for k, v in c.items():
            print(f"  {k}: {v} ({100 * v / max(1, n):.1f} %)")


if __name__ == "__main__":
    main()
