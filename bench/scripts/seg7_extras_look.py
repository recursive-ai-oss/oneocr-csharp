"""What the extra lines (lines that touch no truth line) of a page reading look like, per source of the fold roots.

    python seg7_extras_look.py --fold-roots DIR --hyp DIR_OF_f<N> [--source SUBSTR]

For every hypothesis line with IoU < 0.3 against every truth line it prints, per source, the count and a table over calibrated confidence, raw confidence, text
length and digit share, next to the same columns of the lines that matched a truth line, so a cut (a floor on some column) can be read off.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from seg7_dev_recall import box, iou


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-roots", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--source", default="")
    a = ap.parse_args()
    rows: dict[str, list[tuple[bool, dict]]] = defaultdict(list)
    for f in sorted(Path(a.fold_roots).glob("f*")):
        for sd in sorted(p for p in f.iterdir() if p.is_dir() and a.source in p.name):
            for tp in sorted((sd / "truth").glob("*.json")):
                hp = Path(a.hyp) / f.name / sd.name / tp.name
                if not hp.exists():
                    continue
                tb = [box(l["quad"]) for l in json.loads(tp.read_text())["lines"]]
                for h in json.loads(hp.read_text()).get("lines", []):
                    if not h.get("box") or not (h.get("text") or "").strip():
                        continue
                    ok = any(iou(b, h["box"]) >= 0.3 for b in tb)
                    rows[sd.name.split("__")[0]].append((ok, h))
    for src, rs in sorted(rows.items()):
        print(f"## {src}: {sum(1 for ok, _ in rs if ok)} matched, {sum(1 for ok, _ in rs if not ok)} extra")
        for label, sel in (("matched", [h for ok, h in rs if ok]), ("extra", [h for ok, h in rs if not ok])):
            if not sel:
                continue
            n = len(sel)
            for name, key in (("conf", lambda h: h.get("conf", 0)), ("raw", lambda h: h.get("raw", 0)), ("chars", lambda h: len(h["text"])), ("digits", lambda h: sum(c.isdigit() for c in h["text"]) / len(h["text"]))):
                v = sorted(key(h) for h in sel)
                print(f"  {label:8s} {name:7s} n={n:5d} p10 {v[n // 10]:.3f} p25 {v[n // 4]:.3f} p50 {v[n // 2]:.3f} p75 {v[3 * n // 4]:.3f} p90 {v[9 * n // 10]:.3f}")
        print("  sample extras:", [(h["text"], round(h.get("conf", 0), 2)) for ok, h in rs if not ok][:14])


if __name__ == "__main__":
    main()
