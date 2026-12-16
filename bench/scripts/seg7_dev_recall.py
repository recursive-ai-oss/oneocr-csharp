"""Detection recall and extras of page readings on real display photos whose truth may carry boxes only.

    python bench/scripts/seg7_dev_recall.py --set NAME=TRUTH_DIR:HYP_DIR [--set ...] [--json OUT]

TRUTH_DIR holds `<id>.json` with `lines` (quad, text possibly null); HYP_DIR holds the `<id>.json` that `OneOcr.Bench ms` writes (lines with text and box).
Per set: truth lines, recall at IoU 0.5 and 0.3 (each hypothesis box pairs with one truth line, best overlap first), extra hypothesis lines per
photo (lines that pair with no truth line at 0.3), and, for truth lines that have text, exact line and line CER on the paired lines. Pooled over sets last.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oneocr_bench.seg7_page_score import iou, lev, norm  # noqa: E402


def box(q: list) -> list[float]:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]


def score_set(truth_dir: Path, hyp_dir: Path) -> dict:
    t = {"photos": 0, "lines": 0, "d50": 0, "d30": 0, "extra": 0, "text_lines": 0, "exact": 0, "err": 0, "chars": 0, "missing": 0, "windows": 0, "covered": 0}
    for tp in sorted(truth_dir.glob("*.json")):
        truth = json.loads(tp.read_text())
        hp = hyp_dir / tp.name
        t["photos"] += 1
        if not hp.exists():
            t["missing"] += 1
        hyp = json.loads(hp.read_text()).get("lines", []) if hp.exists() else []
        hb = [(l.get("box"), norm(l.get("text") or "")) for l in hyp if l.get("box") and norm(l.get("text") or "")]
        tl = [(box(l["quad"]), norm(l["text"]) if l.get("text") else None) for l in truth["lines"]]
        t["lines"] += len(tl)
        wins = json.loads(hp.read_text()).get("display_regions", []) if hp.exists() else []
        t["windows"] += len(wins)
        for tb, _ in tl:
            area = max(1e-9, (tb[2] - tb[0]) * (tb[3] - tb[1]))
            if any(max(0, min(tb[2], w[2]) - max(tb[0], w[0])) * max(0, min(tb[3], w[3]) - max(tb[1], w[1])) / area >= 0.5 for w in wins):
                t["covered"] += 1
        pairs = sorted(((iou(tb, b), i, j) for i, (tb, _) in enumerate(tl) for j, (b, _) in enumerate(hb)), reverse=True)
        used_t: dict[int, tuple[float, int]] = {}
        used_h: set[int] = set()
        for v, i, j in pairs:
            if v < 0.3:
                break
            if i in used_t or j in used_h:
                continue
            used_t[i] = (v, j)
            used_h.add(j)
        t["d50"] += sum(1 for v, _ in used_t.values() if v >= 0.5)
        t["d30"] += len(used_t)
        t["extra"] += len(hb) - len(used_h)
        for i, (_, text) in enumerate(tl):
            if text and i in used_t and used_t[i][0] >= 0.5:
                h = hb[used_t[i][1]][1]
                t["text_lines"] += 1
                t["exact"] += h == text
                t["err"] += lev(text, h)
                t["chars"] += len(text)
    return t


def fmt(name: str, t: dict) -> str:
    n = max(1, t["lines"])
    s = f"{name:28s} photos {t['photos']:4d} lines {t['lines']:4d} recall@.5 {100 * t['d50'] / n:5.1f} @.3 {100 * t['d30'] / n:5.1f} extra/photo {t['extra'] / max(1, t['photos']):5.2f} win/photo {t['windows'] / max(1, t['photos']):4.2f} win-cov {100 * t['covered'] / n:5.1f}"
    if t["text_lines"]:
        s += f" | text lines {t['text_lines']} exact {100 * t['exact'] / t['text_lines']:.1f} cer {100 * t['err'] / max(1, t['chars']):.1f}"
    if t["missing"]:
        s += f" | MISSING {t['missing']}"
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    pooled = {}
    out = {}
    for spec in a.set:
        name, rest = spec.split("=", 1)
        td, hd = rest.split(":", 1)
        t = score_set(Path(td), Path(hd))
        out[name] = t
        print(fmt(name, t))
        for k, v in t.items():
            pooled[k] = pooled.get(k, 0) + v
    if len(a.set) > 1:
        print(fmt("POOLED", pooled))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
