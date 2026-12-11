"""Scores page readings of seven-segment display panels against the exact truth of `seg7-dev-v1` / `seg7-sealed-v1`.

    python -m oneocr_bench.seg7_page_score --truth SET_DIR [--truth SET_DIR ...] --hyp HYP_ROOT [--json OUT]

SET_DIR holds `truth/<id>.json` (lines: text, quad); HYP_ROOT holds `<set name>/<id>.json` as written by `OneOcr.Bench ms` (lines with text, conf,
and the line box) and, for black-box engines, the same shape (`lines` with `text` and optionally `box`). Text is normalised the same way for every
engine: NFC, dashes and the minus sign folded to `-`, the degree-like ring (U+00BA, U+02DA, U+25CB) folded to `°`, all whitespace removed (a display
has no word spaces, and engines disagree about the gap between cells).

Metrics, micro-averaged over all truth lines:
  * line CER, order-free: every truth line is paired with the remaining hypothesis line of least edit distance (greedy, smallest distance first);
    an unpaired truth line costs its length. Extra hypothesis lines cost nothing here (reported as `extra_lines_per_panel`).
  * exact line: a truth line equals a hypothesis line after normalisation.
  * value found: the truth line's text occurs inside the page's whole text (all lines joined), the question a user asks of a display.
  * detection recall (when the hypothesis has boxes): a hypothesis box overlaps the truth line's box with IoU >= 0.5; CER on those paired lines
    is reported separately, so detection and recognition are not mixed.
Real-slice pages carry `"real": true` in their truth; they are also pooled apart.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    for a in "\u2010\u2011\u2012\u2013\u2014\u2212":
        s = s.replace(a, "-")
    for a in "\u00ba\u02da\u25cb\u25e6":
        s = s.replace(a, "\u00b0")
    return "".join(s.split())


def lev(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def pair_by_text(truth: list[str], hyp: list[str]) -> list[int | None]:
    cand = sorted(((lev(t, h), i, j) for i, t in enumerate(truth) for j, h in enumerate(hyp)), key=lambda x: (x[0], x[1], x[2]))
    ti, hj = {}, set()
    for d, i, j in cand:
        if i in ti or j in hj:
            continue
        ti[i] = j
        hj.add(j)
    return [ti.get(i) for i in range(len(truth))]


def score_page(truth: dict, hyp: dict) -> dict:
    tl = [(norm(l["text"]), l["quad"]) for l in truth["lines"]]
    hl = [(norm(l["text"]), l.get("box")) for l in hyp.get("lines", []) if norm(l["text"])]
    tt, ht = [t for t, _ in tl], [h for h, _ in hl]
    pairs = pair_by_text(tt, ht)
    err = sum(lev(t, ht[j]) if j is not None else len(t) for t, j in zip(tt, pairs))
    chars = sum(len(t) for t in tt)
    page_text = "".join(ht)
    out = {"lines": len(tt), "chars": chars, "err": err, "exact": sum(1 for t in tt if t in set(ht)), "found": sum(1 for t in tt if t in page_text),
           "extra": max(0, len(ht) - len(tt)), "det": 0, "det_lines": 0, "det_err": 0, "det_chars": 0}  # fmt: skip
    if any(b is not None for _, b in hl):
        out["det_lines"] = len(tt)
        used: set[int] = set()
        for (t, q) in tl:
            xs, ys = [p[0] for p in q], [p[1] for p in q]
            tb = [min(xs), min(ys), max(xs), max(ys)]
            best, bj = 0.0, None
            for j, (h, b) in enumerate(hl):
                if b is None or j in used:
                    continue
                v = iou(tb, b)
                if v > best:
                    best, bj = v, j
            if bj is not None and best >= 0.5:
                used.add(bj)
                out["det"] += 1
                out["det_err"] += lev(t, hl[bj][0])
                out["det_chars"] += len(t)
    return out


def pool(rows: list[dict]) -> dict:
    s = {k: sum(r[k] for r in rows) for k in rows[0]} if rows else {}
    if not rows:
        return {}
    res = {"panels": len(rows), "lines": s["lines"], "cer": round(100 * s["err"] / max(1, s["chars"]), 2), "exact_line": round(100 * s["exact"] / s["lines"], 1),
           "value_found": round(100 * s["found"] / s["lines"], 1), "extra_lines_per_panel": round(s["extra"] / len(rows), 2)}  # fmt: skip
    if s["det_lines"]:
        res["det_recall_iou50"] = round(100 * s["det"] / s["det_lines"], 1)
        res["cer_on_detected"] = round(100 * s["det_err"] / max(1, s["det_chars"]), 2)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", action="append", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    report: dict = {"sets": {}}
    allrows, realrows, synth = [], [], []
    for td in a.truth:
        td = Path(td)
        rows = []
        for tf in sorted((td / "truth").glob("*.json")):
            truth = json.loads(tf.read_text())
            hf = Path(a.hyp) / td.name / f"{truth['id']}.json"
            hyp = json.loads(hf.read_text()) if hf.exists() else {"lines": []}
            r = score_page(truth, hyp)
            rows.append(r)
            (realrows if truth.get("real") else synth).append(r)
            allrows.append(r)
        report["sets"][td.name] = pool(rows)
    report["all"] = pool(allrows)
    report["synthetic"] = pool(synth)
    if realrows:
        report["real"] = pool(realrows)
    print(json.dumps(report, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
