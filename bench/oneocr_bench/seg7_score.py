"""Scorer for segmented-display pages (seven-segment LCD and LED readouts): character error rate and value match.

    python -m oneocr_bench.seg7_score --truth SET_DIR/truth --hyp HYP_DIR [--json OUT]
    python -m oneocr_bench.seg7_score table --truth-root DEV_DIR --hyp-root HYP_ROOT [--json OUT]

Truth is `<id>.txt` per page: the values the display shows, whitespace-separated (`36.0 12:00 AM`); a value is a string of digits, capitals and the
symbols `. - : \u00b0 %`. Hypotheses are `<id>.txt` page text. Text on both sides is NFC, lower case folded to upper (displays show capitals), typographic
minus signs and dashes folded to `-`, the ring sign U+02DA and masculine ordinal U+00BA folded to the degree sign, and every whitespace removed, because where
a reader puts spaces around a display's characters is not what a value is.

Metrics, micro-averaged over pages (a missing hypothesis counts as empty):
  cer     character edit distance between the truth values joined and the hypothesis page text, as the order-free text of the page,
          so characters read from other parts of the page count against the reader (an engine that reads the icons as letters pays for it).
  cer_v   the same, but the hypothesis is first cut down to the characters a display shows (digits, capitals, `. - : degree %`), which
          separates misreads of the display from noise read off the casing and icons.
  value   share of truth values that appear in the hypothesis as a contiguous string (exact). A value that is only digits must not
          be a piece of a longer run of digits in the hypothesis, so `36.0` is not found in `136.05`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

from rapidfuzz.distance import Levenshtein

DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212\u2796"), "-")
RINGS = dict.fromkeys(map(ord, "\u02da\u00ba\u2218\u25e6"), "\u00b0")
SHOWN = re.compile(r"[^0-9A-Z.\-:\u00b0%]")


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).upper().translate(DASHES).translate(RINGS)
    return re.sub(r"\s+", "", text)


def contains_value(hyp: str, value: str) -> bool:
    """Whether `value` is in `hyp` as a contiguous string, and not inside a longer number when it starts or ends with a digit."""
    start = 0
    while (i := hyp.find(value, start)) >= 0:
        before = hyp[i - 1] if i > 0 else ""
        after = hyp[i + len(value)] if i + len(value) < len(hyp) else ""
        glued_left = value[0].isdigit() and (before.isdigit() or (before == "." and i > 1 and hyp[i - 2].isdigit()))
        glued_right = value[-1].isdigit() and (after.isdigit() or (after in ".:" and i + len(value) + 1 < len(hyp) and hyp[i + len(value) + 1].isdigit()))
        if not glued_left and not glued_right:
            return True
        start = i + 1
    return False


def reads_value(hyp_text: str, value: str) -> bool:
    """Whether the page text shows `value`: inside one whitespace-separated word of a line, or as the whole of a run of up to six words of one line
    (a reader that puts spaces between a display's characters still read the value; one that glues two displays together did not)."""
    for line in hyp_text.splitlines():
        words = [norm(w) for w in line.split()]
        for i, w in enumerate(words):
            if contains_value(w, value):
                return True
            run = w
            for j in range(i + 1, min(i + 6, len(words))):
                run += words[j]
                if run == value:
                    return True
    return False


def score_set(truth_dir: Path, hyp_dir: Path) -> dict:
    edits = chars = edits_v = values = found = 0
    pages = 0
    for t in sorted(truth_dir.glob("*.txt")):
        pages += 1
        tokens = [norm(v) for v in t.read_text(encoding="utf-8").split()]
        tokens = [v for v in tokens if v]
        truth = "".join(tokens)
        h = hyp_dir / t.name
        raw = h.read_text(encoding="utf-8") if h.exists() else ""
        hyp = norm(raw)
        shown = SHOWN.sub("", hyp)
        edits += Levenshtein.distance(truth, hyp)
        edits_v += Levenshtein.distance(truth, shown)
        chars += len(truth)
        values += len(tokens)
        found += sum(reads_value(raw, v) for v in tokens)
    pct = lambda a, b: round(100.0 * a / b, 2) if b else None
    return {"pages": pages, "values": values, "cer": pct(edits, chars), "cer_v": pct(edits_v, chars), "value": pct(found, values)}


def table(truth_root: Path, hyp_root: Path) -> dict:
    rows = {}
    for d in sorted(p for p in truth_root.iterdir() if p.is_dir()):
        truth = d / "truth"
        if truth.is_dir() and (hyp_root / d.name).is_dir():
            rows[d.name] = score_set(truth, hyp_root / d.name)
    return rows


def main(argv: list[str]) -> int:
    if argv and argv[0] == "table":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--truth-root", type=Path, required=True)
        ap.add_argument("--hyp-root", type=Path, required=True)
        ap.add_argument("--json", type=Path)
        a = ap.parse_args(argv)
        rows = table(a.truth_root, a.hyp_root)
        print(f"{'set':28} {'pages':>5} {'values':>6} {'CER':>7} {'CER-v':>7} {'value%':>7}")
        for name, r in rows.items():
            print(f"{name:28} {r['pages']:5d} {r['values']:6d} {r['cer']!s:>7} {r['cer_v']!s:>7} {r['value']!s:>7}")
        if a.json:
            a.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--hyp", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    r = score_set(a.truth, a.hyp)
    print(json.dumps(r))
    if a.json:
        a.json.write_text(json.dumps(r, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
