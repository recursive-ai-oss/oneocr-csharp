#!/usr/bin/env python3
"""Reporting curves of the fold display recognizers, fitted out of fold.

    python -m export.display_fold_curves --records OUT.records.json --out DIR

`records` are the fold models' out-of-fold readings written by `eval.display_pool_read_folds` (fold, raw line confidence, exactly right), truth
boxes and found lines alike. The curve of fold F is fitted on the readings of the other folds (read by *their* models, which never saw those
photographs), so nothing fitted or trained on fold F's photographs touches F's curve; the curve of the all-photographs candidate is fitted on all
folds. Container form: one script, `Qseg`, a display readout being one unit (a line).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.calibrate import fit_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs = json.loads(Path(a.records).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for key in [0, 1, 2, 3, "all"]:
        sub = [r for r in recs if key == "all" or r["fold"] != key]
        knots = fit_map(np.array([r["conf"] for r in sub]), np.array([r["right"] for r in sub], dtype=float))
        (out / f"calibration-f{key}.json").write_text(json.dumps({"raw": "word-mean-max-run", "scripts": {"Qseg": knots}}), encoding="utf-8")
        print(key, len(sub), len(knots["x"]), "knots")


if __name__ == "__main__":
    main()
