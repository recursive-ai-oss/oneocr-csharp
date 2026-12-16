"""Where decimal points are lost on real display photos.

    python bench/scripts/seg7_dots.py --set NAME=TRUTH_DIR:HYP_DIR [--set ...]

For every truth line that has text with a '.', the hypothesis line with the best box overlap (IoU >= 0.3) is looked at:
  exact       the line is read as the truth says
  dropped     the reading equals the truth with the point removed (spaces ignored)
  other       any other reading
  unpaired    no hypothesis line overlaps the truth line
and, for the paired ones, how much of the truth box the hypothesis box covers (a crop that cuts the line's ends or its bottom loses points).
Also counts the lines without a point that the hypothesis gives one (inserted points).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oneocr_bench.seg7_page_score import iou, norm  # noqa: E402


def box(q: list) -> list[float]:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]


def squash(s: str) -> str:
    return "".join(s.split())


def cover(tb: list[float], hb: list[float]) -> tuple[float, float, float]:
    """Fractions of the truth box's width and height the hypothesis box spans, and of its bottom edge it reaches (hyp bottom - truth bottom, in truth heights)."""
    w = max(1e-9, tb[2] - tb[0])
    h = max(1e-9, tb[3] - tb[1])
    cx = max(0.0, min(tb[2], hb[2]) - max(tb[0], hb[0])) / w
    cy = max(0.0, min(tb[3], hb[3]) - max(tb[1], hb[1])) / h
    return cx, cy, (hb[3] - tb[3]) / h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--list", type=int, default=0, help="print this many examples per class")
    a = ap.parse_args()
    tot: dict[str, int] = {}
    ex: dict[str, list[str]] = {}
    for spec in a.set:
        name, rest = spec.split("=", 1)
        td, hd = rest.split(":", 1)
        row = {"dot_lines": 0, "exact": 0, "dropped": 0, "other": 0, "unpaired": 0, "nodot_lines": 0, "inserted": 0, "short_x": 0, "short_y": 0, "low_cut": 0}
        for tp in sorted(Path(td).glob("*.json")):
            truth = json.loads(tp.read_text())
            hp = Path(hd) / tp.name
            hyp = json.loads(hp.read_text()).get("lines", []) if hp.exists() else []
            hb = [(l["box"], squash(norm(l.get("text") or ""))) for l in hyp if l.get("box") and norm(l.get("text") or "")]
            for l in truth["lines"]:
                if not l.get("text"):
                    continue
                t = squash(norm(l["text"]))
                tb = box(l["quad"])
                best = max(((iou(tb, b), j) for j, (b, _) in enumerate(hb)), default=(0.0, -1))
                dot = "." in t
                row["dot_lines" if dot else "nodot_lines"] += 1
                if best[0] < 0.3:
                    if dot:
                        row["unpaired"] += 1
                    continue
                h = hb[best[1]][1]
                if not dot:
                    if "." in h:
                        row["inserted"] += 1
                    continue
                cx, cy, low = cover(tb, hb[best[1]][0])
                if h == t:
                    kind = "exact"
                elif h == t.replace(".", ""):
                    kind = "dropped"
                else:
                    kind = "other"
                row[kind] += 1
                if kind != "exact":
                    if cx < 0.9:
                        row["short_x"] += 1
                    if cy < 0.9:
                        row["short_y"] += 1
                    ex.setdefault(kind, []).append(f"{name}/{tp.stem}: truth {t!r} read {h!r} cover x{cx:.2f} y{cy:.2f} iou {best[0]:.2f}")
        print(name, row)
        for k, v in row.items():
            tot[k] = tot.get(k, 0) + v
    print("POOLED", tot)
    for k, v in ex.items():
        for s in v[: a.list]:
            print(k, s)


if __name__ == "__main__":
    main()
