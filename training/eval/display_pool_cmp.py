#!/usr/bin/env python3
"""Compares recognizer runs of `eval.display_pool_read_folds` on the same finder dumps: values exact and line CER, on the found lines
(no tile re-read, and with it) and on the truth boxes.

    python -m eval.display_pool_cmp NAME=DIR [NAME=DIR ...] [--groups ALL pool:eval2 source:wikimedia_commons]

DIR holds `base.read.json` (the finder's lines) and `tf.read.json` (with the tile re-read, tau 0.95), as written by train/display_rec.sh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GROUPS = ["ALL", "pool:eval2", "source:wikimedia_commons", "pool:dev1", "source:yuva_eb"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--groups", nargs="+", default=GROUPS)
    a = ap.parse_args()
    print("| run | group | lines | truth boxes exact / CER | found lines exact / CER | + tile re-read exact / CER |")
    print("|---|---|---|---|---|---|")
    for spec in a.runs:
        name, d = spec.split("=", 1)
        base = json.loads((Path(d) / "base.read.json").read_text())
        tf = json.loads((Path(d) / "tf.read.json").read_text())
        for g in a.groups:
            tb = base.get(f"fold model|truth boxes|{g}")
            fb = base.get(f"fold model|fold refiner lines|{g}")
            ft = tf.get(f"fold model|fold refiner lines|{g}")
            if not tb or not fb or not ft:
                continue
            print(
                f"| {name} | {g} | {tb['lines']} | {tb['exact_pct']} / {tb['line_cer_pct']} | {fb['exact_pct']} / {fb['line_cer_pct']} | "
                f"{ft['exact_pct']} / {ft['line_cer_pct']} |"
            )


if __name__ == "__main__":
    main()
