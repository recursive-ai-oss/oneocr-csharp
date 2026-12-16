"""How each truth line of a display set is covered by the lines a run found: a box of its own, a longer box, several parts, or nothing.

    python3 bench/scripts/seg7_box_breakdown.py --truth SET_DIR [--truth SET_DIR ...] --hyp HYP_ROOT [--regions] [--real]

HYP_ROOT holds `<set name>/<id>.json` as written by `OneOcr.Bench ms` (lines with boxes); a real-photo set (--real) is one set directory whose
hypothesis files sit directly in HYP_ROOT. With --regions the truth lines are limited to those whose centre lies in a `display` region of the
page model written beside the line file (`<id>.page.json`, from `ms --markdown 1`).

Classes, in this order, for each truth line T (boxes are axis-aligned; "inside" is the share of the box's area):
  exact   a found line has IoU >= 0.5 with T
  longer  a found line holds >= 80% of T and is more than twice T's area (the readout was merged with its neighbours or its frame)
  parts   two or more found lines each lie >= 60% inside T and together cover >= 50% of T's width (the readout was cut)
  shifted a found line overlaps T by IoU >= 0.2 but fails the rules above (wrong extent or height)
  missed  nothing overlaps T that much
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from oneocr_bench.seg7_page_score import iou
from oneocr_bench.seg7_real_table import box_of


def area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a: list[float], b: list[float]) -> float:
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def classify(t: list[float], found: list[list[float]]) -> str:
    if any(iou(t, f) >= 0.5 for f in found):
        return "exact"
    at = area(t)
    if at <= 0:
        return "missed"
    if any(inter(t, f) / at >= 0.8 and area(f) > 2 * at for f in found):
        return "longer"
    inside = [f for f in found if area(f) > 0 and inter(t, f) / area(f) >= 0.6]
    if len(inside) >= 2 and sum(min(f[2], t[2]) - max(f[0], t[0]) for f in inside) >= 0.5 * (t[2] - t[0]):
        return "parts"
    if any(iou(t, f) >= 0.2 for f in found):
        return "shifted"
    return "missed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", action="append", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--regions", action="store_true")
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    counts: dict[str, int] = {}
    for td in map(Path, a.truth):
        hdir = Path(a.hyp) if a.real else Path(a.hyp) / td.name
        for tp in sorted((td / "truth").glob("*.json")):
            t = json.loads(tp.read_text())
            hp = hdir / tp.name
            found = [h["box"] for h in json.loads(hp.read_text()).get("lines", []) if h.get("box")] if hp.exists() else []
            regs: list[list[float]] | None = None
            if a.regions:
                pp = hdir / (tp.stem + ".page.json")
                if not pp.exists():
                    continue
                regs = [r["bounds"] for r in json.loads(pp.read_text())["pages"][0]["regions"] if r["role"] == "display"]
            for ln in t["lines"]:
                box = box_of(ln["quad"])
                if regs is not None:
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    if not any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regs):
                        continue
                c = classify(box, found)
                counts[c] = counts.get(c, 0) + 1
    n = sum(counts.values())
    print(f"truth lines {n}: " + ", ".join(f"{k} {counts.get(k, 0)} ({100 * counts.get(k, 0) / max(1, n):.1f}%)" for k in ("exact", "longer", "parts", "shifted", "missed")))


if __name__ == "__main__":
    main()
