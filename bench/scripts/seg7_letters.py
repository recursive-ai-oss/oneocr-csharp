"""Letters on displays: how many truth lines that hold a letter are found and read exactly right.

    python bench/scripts/seg7_letters.py --set NAME=TRUTH_DIR:HYP_DIR [--set ...] [--drawn-only]

TRUTH_DIR holds `<id>.json` with `lines` (quad, text, optionally `kind`: "7" or "14" for a line drawn in segments, "print" for printed text);
HYP_DIR holds the `<id>.json` that `OneOcr.Bench ms` writes (lines with text and box). A truth line is a letter line when its text holds a letter
or a degree sign; with --drawn-only, lines of kind "print" are left out (a printed legend is read by the ordinary recognizer). Per set and pooled:
letter lines, found (a hypothesis box overlaps the truth box with IoU >= 0.5), read exactly right (found, and the text equals the truth after
the scorer's normalisation), and the same two numbers for the digit-only lines of the same photos, so a letters gain can be read against the digits.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oneocr_bench.seg7_page_score import iou, norm  # noqa: E402

LETTER = re.compile(r"[A-Za-z\u00b0]")


def box(q: list) -> list[float]:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]


def score_set(truth_dir: Path, hyp_dir: Path, drawn_only: bool) -> dict:
    rows = {"letter": [0, 0, 0], "digit": [0, 0, 0]}
    for tp in sorted(truth_dir.glob("*.json")):
        truth = json.loads(tp.read_text())
        hp = hyp_dir / tp.name
        hyp = json.loads(hp.read_text()).get("lines", []) if hp.exists() else []
        taken: set[int] = set()
        for line in truth.get("lines", []):
            text = line.get("text")
            if not text or (drawn_only and line.get("kind") == "print"):
                continue
            key = "letter" if LETTER.search(text) else "digit"
            rows[key][0] += 1
            tb = box(line["quad"])
            best, best_i = 0.0, -1
            for i, h in enumerate(hyp):
                if i in taken or not h.get("box"):
                    continue
                v = iou(tb, h["box"])
                if v > best:
                    best, best_i = v, i
            if best >= 0.5:
                taken.add(best_i)
                rows[key][1] += 1
                if norm(hyp[best_i].get("text", "")) == norm(text):
                    rows[key][2] += 1
    return rows


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:5.1f}" if b else "  n/a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--drawn-only", action="store_true")
    args = ap.parse_args()
    total = {"letter": [0, 0, 0], "digit": [0, 0, 0]}
    print(f"{'set':34s} {'letter lines':>12s} {'found %':>8s} {'exact %':>8s} | {'digit lines':>11s} {'found %':>8s} {'exact %':>8s}")
    for spec in args.set:
        name, paths = spec.split("=", 1)
        t, h = paths.split(":", 1)
        r = score_set(Path(t), Path(h), args.drawn_only)
        for k in total:
            for j in range(3):
                total[k][j] += r[k][j]
        print(f"{name:34s} {r['letter'][0]:12d} {pct(r['letter'][1], r['letter'][0]):>8s} {pct(r['letter'][2], r['letter'][0]):>8s} | {r['digit'][0]:11d} {pct(r['digit'][1], r['digit'][0]):>8s} {pct(r['digit'][2], r['digit'][0]):>8s}")
    t = total
    print(f"{'ALL':34s} {t['letter'][0]:12d} {pct(t['letter'][1], t['letter'][0]):>8s} {pct(t['letter'][2], t['letter'][0]):>8s} | {t['digit'][0]:11d} {pct(t['digit'][1], t['digit'][0]):>8s} {pct(t['digit'][2], t['digit'][0]):>8s}")


if __name__ == "__main__":
    main()
