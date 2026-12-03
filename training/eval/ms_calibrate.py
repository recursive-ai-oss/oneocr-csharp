"""Per-script calibration of a family recognizer: raw word confidence -> probability the word is exactly right.

    uv run python -m eval.ms_calibrate --checkpoint best.pt --family cjk --calib DIR --dev DIR --out calibration.json

Follows the container contract (docs: model container, "Calibration"): a character is a run of equal arg-max non-blank steps with the largest
softmax probability of that class over the run; a word's raw confidence is the mean over its runs; words end at a whitespace class and, for
characters of scripts written without spaces (Han, kana), where the empty stretch between two runs is wider than 0.6 em (em = 2/3 of the
crop height, so `0.4 * height / stride` steps). A word is "right" when every one of its characters is aligned to the reference and the
reference characters are consecutive (nothing deleted inside it), and, where a space bounds it, the reference has a space or the line's end
there. Curves are keyed by the word's dominant ISO 15924 script and fitted (isotonic, <= 64 knots) on the calibration crops only; ECE is
reported on the dev crops with 15 equal-width bins.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from data.families_ms import FAMILIES, dominant_script, script_of
from eval.calibrate import apply_map, ece, fit_map
from eval.ms_lines import DevSet, load_model, logits_of
from models.crnn import input_height

UNSPACED = {"Hani", "Hira", "Kana"}
STRIDE = 4


def runs_of(logits: torch.Tensor) -> list[tuple[int, float, int, int]]:
    """(class, max probability, first step, last step) per character run."""
    p = torch.softmax(logits.float(), -1)
    ids = p.argmax(-1).tolist()
    top = p.max(-1).values.tolist()
    out: list[list] = []
    prev = 0
    for t, i in enumerate(ids):
        if i != 0:
            if i == prev:
                out[-1][1] = max(out[-1][1], top[t])
                out[-1][3] = t
            else:
                out.append([i, top[t], t, t])
        prev = i
    return [tuple(r) for r in out]


def words_of(runs, charset: list[str], height: int) -> list[dict]:
    """Words of a line: run index ranges, raw confidence, text, and whether a space (rather than a gap) bounds each side."""
    gap_steps = int(0.4 * height / STRIDE) + 1
    words: list[dict] = []
    cur: list[int] = []
    cut_left = True  # the word starts after a space or at the line's start

    def flush(cut_right: bool) -> None:
        nonlocal cur, cut_left
        if cur:
            text = "".join(charset[runs[k][0]] for k in cur)
            raw = float(np.float32(np.mean([np.float32(runs[k][1]) for k in cur])))
            words.append({"runs": list(cur), "text": text, "raw": raw, "space_left": cut_left, "space_right": cut_right})
        cur = []

    for k, (cls, _p, a, _b) in enumerate(runs):
        ch = charset[cls]
        if ch.strip() == "":
            flush(True)
            cut_left = True
            continue
        if cur:
            prev_ch = charset[runs[cur[-1]][0]]
            gap = a - runs[cur[-1]][3] - 1
            if gap >= gap_steps and script_of(prev_ch) in UNSPACED and script_of(ch) in UNSPACED:
                flush(False)
                cut_left = False
        cur.append(k)
    flush(True)
    return words


def line_words(charset: list[str], height: int, logits: torch.Tensor, ref: str) -> list[dict]:
    runs = runs_of(logits)
    hyp = "".join(charset[r[0]] for r in runs)
    words = words_of(runs, charset, height)
    amap: dict[int, int] = {}
    for op in Levenshtein.opcodes(hyp, ref):
        if op.tag == "equal":
            for d in range(op.src_end - op.src_start):
                amap[op.src_start + d] = op.dest_start + d
    for w in words:
        idx = w["runs"]  # run k is character k of `hyp`
        ok = all(k in amap for k in idx) and all(amap[idx[i + 1]] == amap[idx[i]] + 1 for i in range(len(idx) - 1))
        if ok and w["space_left"] and amap[idx[0]] > 0 and ref[amap[idx[0]] - 1].strip() != "":
            ok = False
        if ok and w["space_right"]:
            nxt = amap[idx[-1]] + 1
            if nxt < len(ref) and ref[nxt].strip() != "":
                ok = False
        w["right"] = bool(ok)
    return words


def line_unit(words: list[dict], ref: str, first: str) -> tuple[str, float, bool]:
    """One unit per line for scripts written without spaces: the page stage emits a whole line as one unit there, so its confidence is
    the character-weighted mean of the word confidences and it is right when the line equals the reference."""
    text = "".join(w["text"] for w in words)
    n = [len(w["text"]) for w in words]
    raw = float(np.float32(sum(w["raw"] * k for w, k in zip(words, n)) / max(1, sum(n))))
    return dominant_script(text, first), raw, text == "".join(ref.split())


def samples(model, charset: list[str], root: Path, family: str, lang: str | None = None, units: str = "words") -> dict[str, list[tuple[str, float, bool]]]:
    """Per language: (script, raw confidence, right) for every hypothesis word of the crops under `root`."""
    fam = FAMILIES[family]
    height = input_height(model.config)
    first = fam["scripts"][0]
    out: dict[str, list] = {}
    for lg in fam["langs"]:
        if lang and lg != lang:
            continue
        data = DevSet(root / lg, charset, height)
        rows = []
        for i, lg_ in logits_of(model, data):
            ws = line_words(charset, height, lg_, data.texts[i])
            if units == "lines" and ws and dominant_script("".join(w["text"] for w in ws), first) in UNSPACED:
                rows.append(line_unit(ws, data.texts[i], first))
                continue
            for w in ws:
                rows.append((dominant_script(w["text"], first), w["raw"], w["right"]))
        out[lg] = rows
    return out


def fit(calib: dict[str, list], min_words: int = 200) -> dict:
    by: dict[str, list] = {}
    for rows in calib.values():
        for s, c, ok in rows:
            by.setdefault(s, []).append((c, ok))
    curves = {}
    for s, v in sorted(by.items()):
        if len(v) >= min_words:
            conf = np.array([c for c, _ in v])
            ok = np.array([o for _, o in v], dtype=float)
            curves[s] = fit_map(conf, ok)
    return {"raw": "word-mean-max-run", "scripts": curves}


def ece_by_language(dev: dict[str, list], cal: dict) -> dict:
    res = {}
    for lg, rows in dev.items():
        conf = np.array([apply_map(c, cal["scripts"][s]) if s in cal["scripts"] else c for s, c, _ in rows])
        raw = np.array([c for _, c, _ in rows])
        ok = np.array([o for _, _, o in rows], dtype=float)
        res[lg] = {"words": len(rows), "accuracy": float(ok.mean()), "ece_raw": ece(raw, ok), "ece_calibrated": ece(conf, ok)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    ap.add_argument("--units", choices=["words", "lines"], default="words",
                    help="lines: scripts without spaces are calibrated per emitted line, as the page reports them")
    a = ap.parse_args()
    model, ck = load_model(a.checkpoint)
    charset = ck["charset"]
    cal_samples = samples(model, charset, Path(a.calib), a.family, units=a.units)
    cal = fit(cal_samples)
    Path(a.out).write_text(json.dumps(cal), encoding="utf-8")
    dev_samples = samples(model, charset, Path(a.dev), a.family, units=a.units)
    rep = {"curves": {s: len(c["x"]) for s, c in cal["scripts"].items()}, "calib_words": {k: len(v) for k, v in cal_samples.items()},
           "dev_ece": ece_by_language(dev_samples, cal)}  # fmt: skip
    print(json.dumps(rep, indent=1))
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
