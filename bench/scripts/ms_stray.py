#!/usr/bin/env python3
"""Counts the output lines of a multi-script run (--layoutdump 1) that stand on no text of the truth.

A tiny line is one of at most 3 characters whose width or height is under a quarter of the page's median line height (listed with the strays
when --show is given; it may stand on text).
A stray line is one whose box shares less than a third of the smaller area with the ink box of every truth word (grown by 6 px):
it was read from something that is not text. Truth is the generator's per-word ink boxes; page units are pixels.

usage: ms_stray.py DEV_ROOT OUT_ROOT SET... [--show]
"""
import glob
import json
import os
import sys

GROW = 6
MIN_COVER = 0.34


def on_text(box, truth):
    """Whether the box shares at least a third of the smaller area with some truth word's ink box."""
    x0, y0, x1, y1 = box
    area = max(1, (x1 - x0) * (y1 - y0))
    for a, b, c, d in truth:
        w = min(x1, c + GROW) - max(x0, a - GROW)
        h = min(y1, d + GROW) - max(y0, b - GROW)
        if w > 0 and h > 0 and w * h >= MIN_COVER * min(area, (c - a + 2 * GROW) * (d - b + 2 * GROW)):
            return True
    return False


def main():
    args = sys.argv[1:]
    show = "--show" in args
    args = [a for a in args if a != "--show"]
    dev, out, sets = args[0], args[1], args[2:]
    for s in sets:
        pages = lines = stray = tiny = 0
        examples = []
        diag = {}
        turned = []
        for f in sorted(glob.glob(os.path.join(out, s, "*.layout.tsv"))):
            pid = os.path.basename(f)[: -len(".layout.tsv")]
            truth_doc = json.load(open(os.path.join(dev, s, "truth", pid + ".json"), encoding="utf-8"))
            truth = [tuple(w.get("ink") or w["box"]) for w in truth_doc["words"]]
            pages += 1
            heights = []
            for row in open(f, encoding="utf-8").read().split("\n"):
                c = row.split("\t", 7)
                if len(c) == 8 and not row.startswith("#"):
                    heights.append(float(c[5]) - float(c[3]))
            page_boxes = [[float(v) for v in r.split("\t", 7)[2:6]] for r in open(f, encoding="utf-8").read().split("\n") if not r.startswith("#") and len(r.split("\t", 7)) == 8]
            median = sorted(heights)[len(heights) // 2] if heights else 0
            for row in open(f, encoding="utf-8").read().split("\n"):
                if row.startswith("#diag"):
                    parts = row.split("\t")
                    diag[parts[1]] = diag.get(parts[1], 0) + 1
                    if parts[1] == "OCR106":
                        turned.append((pid, parts[2][-34:]))
                    continue
                if not row or row.startswith("#"):
                    continue
                cols = row.split("\t", 7)
                if len(cols) < 8 or not cols[7].strip():
                    continue
                lines += 1
                box = [float(v) for v in cols[2:6]]
                if len(cols[7].strip()) <= 3 and (box[2] - box[0] < 0.25 * median or box[3] - box[1] < 0.25 * median):
                    tiny += 1
                    if show:
                        inside = any(o is not box and o[0] <= box[0] and o[1] <= box[1] and o[2] >= box[2] and o[3] >= box[3] and o != box for o in page_boxes)
                        examples.append((pid, [int(v) for v in box], cols[6], cols[7], "tiny", "inside another line" if inside else "alone"))
                if not on_text(box, truth):
                    stray += 1
                    if show:
                        examples.append((pid, [int(v) for v in box], cols[6], cols[7]))
        print(f"{s}: pages {pages} lines {lines} stray {stray} tiny {tiny} diag {dict(sorted(diag.items()))} turned {turned}")
        for e in examples:
            print("   ", e)


main()
