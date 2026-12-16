"""Where the misses of a page-level read of real display photos are.

    python3 bench/scripts/seg7_miss_breakdown.py --truth SET_DIR --hyp HYP_DIR

Each truth line is paired with the hypothesis line that overlaps it most (IoU >= 0.5). Classes: exact; misread (paired, other text), split by what differs
(only the decimal point, one digit, other); not found (no line overlaps it at 0.5, split into 'overlapped at 0.3' and 'nothing there'). Also the
hypothesis lines that pair with no truth line (extras), per photo. Text is compared as the page scorer does after its normalisation.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from oneocr_bench.seg7_page_score import iou, lev, norm
from oneocr_bench.seg7_real_table import box_of


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--hyp", required=True)
    a = ap.parse_args()
    c: Counter[str] = Counter()
    extras = photos = 0
    for tp in sorted((Path(a.truth) / "truth").glob("*.json")):
        t = json.loads(tp.read_text())
        hp = Path(a.hyp) / tp.name
        hyp = json.loads(hp.read_text()).get("lines", []) if hp.exists() else []
        photos += 1
        used: set[int] = set()
        for line in t["lines"]:
            tb, tt = box_of(line["quad"]), norm(line["text"] or "")
            best, bi = 0.0, -1
            for i, h in enumerate(hyp):
                if h.get("box") and (v := iou(h["box"], tb)) > best:
                    best, bi = v, i
            c["truth lines"] += 1
            if best >= 0.5:
                used.add(bi)
                ht = norm(hyp[bi]["text"])
                if ht == tt:
                    c["exact"] += 1
                else:
                    c["misread"] += 1
                    if ht.replace(".", "") == tt.replace(".", ""):
                        c["  misread: only the decimal point"] += 1
                    elif len(ht) == len(tt) and sum(x != y for x, y in zip(ht, tt)) == 1:
                        c["  misread: one character"] += 1
                    elif lev(ht, tt) <= max(1, len(tt) // 3):
                        c["  misread: close (few edits)"] += 1
                    else:
                        c["  misread: other"] += 1
            elif best >= 0.3:
                c["not found: overlapped below 0.5"] += 1
            else:
                c["not found: nothing there"] += 1
        extras += sum(1 for i, h in enumerate(hyp) if i not in used and h.get("box"))
    for k, v in c.items():
        print(f"{k:40s}{v:6d}")
    print(f"{'extra lines per photo':40s}{extras / max(1, photos):6.2f}")


if __name__ == "__main__":
    main()
