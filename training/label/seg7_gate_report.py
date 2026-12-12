"""Agreement of the model keep check with the visual keep/drop decisions (cells of sheets listed in data/display_ai_checked.json).

    python3 -m label.seg7_gate_report --cells cells.jsonl --keep keepcheck.jsonl

A false keep is a cell the model keeps that the visual check dropped; the gate is acceptable at false keeps <= 3% of its kept cells.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--keep", required=True)
    ap.add_argument("--field", default="match", help="match (loose) or strict")
    a = ap.parse_args()
    cells = {r["id"]: r for r in map(json.loads, Path(a.cells).read_text().splitlines()) if r}
    gate = {r["id"]: r for r in map(json.loads, Path(a.keep).read_text().splitlines()) if r}
    both = [(cells[i], gate[i]) for i in gate if i in cells and cells[i]["checked"]]
    tp = sum(c["kept"] and g[a.field] for c, g in both)
    fk = [c["id"] for c, g in both if g[a.field] and not c["kept"]]
    fd = [c["id"] for c, g in both if not g[a.field] and c["kept"]]
    td = sum((not c["kept"]) and (not g[a.field]) for c, g in both)
    kept_by_gate = tp + len(fk)
    print(
        json.dumps(
            {
                "cells": len(both),
                "agree": tp + td,
                "gate_keeps": kept_by_gate,
                "false_keeps": len(fk),
                "false_keep_rate": round(len(fk) / max(1, kept_by_gate), 4),
                "false_drops": len(fd),
                "visual_kept": tp + len(fd),
                "false_keep_ids": fk,
                "false_drop_ids": fd,
            }
        )
    )


if __name__ == "__main__":
    main()
