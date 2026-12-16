"""Calibration of display lines read by `OneOcr.Bench ms`: expected calibration error of the line confidence.

    python3 bench/scripts/seg7_line_ece.py --truth SET_DIR [--truth SET_DIR ...] --hyp HYP_ROOT

A hypothesis line is paired with the truth line its box overlaps most (IoU >= 0.5); it is right when the two agree after the page scorer's
normalisation. Lines that touch no truth line are wrong (junk). 15 equal-width bins, as the page scorer's ECE for words. Prints the pooled
ECE, the mean confidence and the exact rate (so over- or under-confidence shows), and the same for lines paired with a truth line only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from oneocr_bench.seg7_page_score import iou, norm
from oneocr_bench.seg7_real_table import box_of


def ece(rows: list[tuple[float, int]], bins: int = 15) -> tuple[float, float, float]:
    if not rows:
        return 0.0, 0.0, 0.0
    tot = 0.0
    for b in range(bins):
        sel = [(c, k) for c, k in rows if min(int(c * bins), bins - 1) == b]
        if sel:
            tot += len(sel) * abs(sum(c for c, _ in sel) / len(sel) - sum(k for _, k in sel) / len(sel))
    n = len(rows)
    return tot / n, sum(c for c, _ in rows) / n, sum(k for _, k in rows) / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", action="append", required=True)
    ap.add_argument("--hyp", required=True)
    a = ap.parse_args()
    allr: list[tuple[float, int]] = []
    paired: list[tuple[float, int]] = []
    for td in a.truth:
        td = Path(td)
        for tp in sorted((td / "truth").glob("*.json")):
            t = json.loads(tp.read_text())
            hp = Path(a.hyp) / td.name / tp.name
            if not hp.exists():
                continue
            lines = json.loads(hp.read_text()).get("lines", [])
            tl = [(norm(x["text"]), box_of(x["quad"])) for x in t["lines"]]
            for h in lines:
                if not h.get("box") or "conf" not in h:
                    continue
                best, bi = 0.0, None
                for text, box in tl:
                    v = iou(h["box"], box)
                    if v > best:
                        best, bi = v, text
                ok = int(best >= 0.5 and norm(h["text"]) == bi)
                allr.append((float(h["conf"]), ok))
                if best >= 0.5:
                    paired.append((float(h["conf"]), ok))
    for name, rows in (("all lines", allr), ("paired lines", paired)):
        e, c, k = ece(rows)
        print(f"{name:13s} n={len(rows):5d} ECE={100 * e:5.2f} mean conf={100 * c:5.1f} exact={100 * k:5.1f}")


if __name__ == "__main__":
    main()
