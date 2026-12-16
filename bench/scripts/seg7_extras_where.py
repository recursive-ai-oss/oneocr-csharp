"""Where the extra lines of a source are: inside a display window or outside, and what they read.

    python bench/scripts/seg7_extras_where.py --fold-roots DIR --hyp DIR --source SUBSTR [--show N]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oneocr_bench.seg7_page_score import iou, norm  # noqa: E402
from seg7_dev_recall import box  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-roots", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--show", type=int, default=25)
    a = ap.parse_args()
    roots, hyp = Path(a.fold_roots), Path(a.hyp)
    c: Counter = Counter()
    shown = 0
    for f in sorted(p for p in roots.iterdir() if p.name.startswith("f")):
        for sd in sorted(p for p in f.iterdir() if p.is_dir() and p.name.split("__")[0] == a.source):
            for tp in sorted((sd / "truth").glob("*.json")):
                hp = hyp / f.name / sd.name / tp.name
                if not hp.exists():
                    continue
                h = json.loads(hp.read_text())
                tb = [box(l["quad"]) for l in json.loads(tp.read_text())["lines"]]
                wins = h.get("display_regions", [])
                c["photos"] += 1
                c["photos_with_window"] += 1 if wins else 0
                for l in h.get("lines", []):
                    b = l.get("box")
                    t = norm(l.get("text") or "")
                    if not b or not t:
                        continue
                    if any(iou(x, b) >= 0.3 for x in tb):
                        continue
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    inside = any(w[0] <= cx <= w[2] and w[1] <= cy <= w[3] for w in wins)
                    kind = ("in" if inside else ("out" if wins else "nowin")) + ("-digit" if any(ch.isdigit() for ch in t) else "-nodigit") + ("-1ch" if len(t) <= 1 else "")
                    c[kind] += 1
                    if shown < a.show and kind.startswith(("out", "nowin")):
                        shown += 1
                        print(f"{tp.stem} {kind} {t!r}")
    n = max(1, c["photos"])
    print({k: (v if k.startswith("photos") else round(v / n, 2)) for k, v in sorted(c.items())})


if __name__ == "__main__":
    main()
