"""Calibration of the seven-segment display recognizer: raw word confidence -> probability the word is exactly right.

    uv run python -m eval.seg7_calibrate --checkpoint best.pt --calib DIR --dev DIR [--dev DIR ...] --out calibration.json [--report r.json]

The container contract as for the family recognizers (eval/ms_calibrate.py: runs, word units, the exactly-right rule, isotonic curve with at
most 64 knots, ECE over 15 equal-width bins). A word of digits and marks belongs to the one script the model declares (`Qseg`); a word with Latin letters takes its Unicode
script (`Latn`), as the reading engine decides it, so there are two curves (each fitted when it has enough words). The curve is fitted on the calibration lines only; ECE is reported on each dev set, raw and calibrated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.families_ms import FAMILIES
from eval.calibrate import apply_map, ece, fit_map
from eval.ms_calibrate import line_words
from eval.ms_lines import DevSet, load_model, logits_of
from models.crnn import input_height

SCRIPT = FAMILIES["seg7"]["scripts"][0]


def script_of_word(text: str) -> str:
    return "Latn" if any(c.isalpha() for c in text) else SCRIPT


def word_samples(model, charset: list[str], root: Path) -> list[tuple[str, float, bool]]:
    height = input_height(model.config)
    data = DevSet(root, charset, height)
    data.texts = data.logical
    rows = []
    for i, lg in logits_of(model, data):
        for w in line_words(charset, height, lg, data.texts[i]):
            rows.append((script_of_word(w["text"]), w["raw"], bool(w["right"])))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--dev", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    a = ap.parse_args()
    model, ck = load_model(a.checkpoint)
    charset = ck["charset"]
    cal_rows = word_samples(model, charset, Path(a.calib))
    curves = {}
    for sc in (SCRIPT, "Latn"):
        sub = [(c, o) for s_, c, o in cal_rows if s_ == sc]
        if len(sub) >= 200:
            curves[sc] = fit_map(np.array([c for c, _ in sub]), np.array([o for _, o in sub], dtype=float))
    cal = {"raw": "word-mean-max-run", "scripts": curves}
    Path(a.out).write_text(json.dumps(cal), encoding="utf-8")
    rep = {"calib_words": {sc: sum(1 for s_, _, _ in cal_rows if s_ == sc) for sc in (SCRIPT, "Latn")}, "knots": {k: len(v["x"]) for k, v in curves.items()}, "dev": {}}
    for item in a.dev:
        name, d = item.split("=", 1)
        rows = word_samples(model, charset, Path(d))
        raw = np.array([c for _, c, _ in rows])
        right = np.array([o for _, _, o in rows], dtype=float)
        calibrated = np.array([apply_map(c, curves[s_]) if s_ in curves else c for s_, c, _ in rows])
        rep["dev"][name] = {"words": len(rows), "accuracy": float(right.mean()), "ece_raw": ece(raw, right), "ece_calibrated": ece(calibrated, right)}
    print(json.dumps(rep, indent=1))
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
