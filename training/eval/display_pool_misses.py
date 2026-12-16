#!/usr/bin/env python3
"""Why a truth readout is not matched (IoU 0.5) by the lines a refiner found:
a table per source from an `eval.display_pool_oof --dump` file.

    python -m eval.display_pool_misses --dump DUMP.json --refiner NAME --out OUT.json

Causes, in this order, for each truth line with no partner:
  none     no found line touches it (largest IoU below 0.05)
  split    two or more found lines lie mostly (>= 0.6 of their area) inside it: the digits were boxed one by one or in groups
  merged   one found line holds it (>= 0.8 of the truth inside) and is more than twice its area: it was boxed together with its neighbours
  shifted  a found line overlaps it but not enough (the box is the right object, drawn another way)
Extras are found lines that match no truth line, with the share that sits inside a truth box (a second box on the same readout).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from eval.display_pool_read import iou, match


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--refiner", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dump = json.loads(Path(a.dump).read_text())
    rows: dict = {}
    for d in dump.values():
        truth, pred = d["truth"], d["lines"].get(a.refiner)
        if pred is None:
            continue
        mt = match(truth, pred)
        used = set(mt.values())
        for key in ("ALL", d["source"]):
            r = rows.setdefault(key, Counter())
            r["truth"] += len(truth)
            r["matched"] += len(mt)
            r["extras"] += len(pred) - len(used)
            r["photos"] += 1
            for j, p in enumerate(pred):
                if j not in used and any(inter(p, t) / max(1.0, area(p)) >= 0.5 for t in truth):
                    r["extra_on_readout"] += 1
        for i, t in enumerate(truth):
            if i in mt:
                continue
            best = max((iou(t, p) for p in pred), default=0.0)
            inside = [p for p in pred if inter(p, t) / max(1.0, area(p)) >= 0.6]
            holder = [p for p in pred if inter(p, t) / max(1.0, area(t)) >= 0.8 and area(p) > 2 * area(t)]
            cause = "none" if best < 0.05 else "split" if len(inside) >= 2 else "merged" if holder else "shifted"
            for key in ("ALL", d["source"]):
                rows[key][cause] += 1
    out = {k: dict(v) for k, v in sorted(rows.items())}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("source | photos truth matched | none split merged shifted | extras (on a readout)")
    for k, v in out.items():
        print(
            f"{k} | {v['photos']} {v['truth']} {v['matched']} | {v.get('none', 0)} {v.get('split', 0)} {v.get('merged', 0)} "
            f"{v.get('shifted', 0)} | {v['extras']} ({v.get('extra_on_readout', 0)})"
        )


if __name__ == "__main__":
    main()
