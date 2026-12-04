"""Per-page error shares for the sets of a run: which pages carry the errors, and what kind.

    python3 ms_pagecauses.py DEV_ROOT RUN_ROOT SET[,SET...] [--top 4]

For every page: reference units, errors by the set's CER definition, the bag part (substitutions and drops that no reordering explains), the
order part, and the line counts. The last columns give the share of the set's total errors the page carries.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oneocr_bench.ms_score import normalize_ms, page_scores  # noqa: E402

LANGS = {"zhhans": "zh-Hans", "zhhant": "zh-Hant"}


def main() -> None:
    root, run, sets = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 4
    for name in sets:
        lang = LANGS.get(name.split("-")[1], name.split("-")[1])
        rows = []
        for t in sorted((root / name / "truth").glob("*.txt")):
            h = run / name / t.name
            ttxt = t.read_text(encoding="utf-8")
            htxt = h.read_text(encoding="utf-8") if h.exists() else ""
            s = page_scores(ttxt, htxt, lang)
            rows.append((t.stem, s, len(normalize_ms(ttxt, lang)), len(normalize_ms(htxt, lang))))
        key = "char_errors"
        tot = sum(r[1][key] for r in rows) or 1
        ref = sum(r[1]["ref_chars"] for r in rows) or 1
        print(f"== {name}: CER {100 * tot / ref:.2f}%  order-part {100 * sum(r[1]['order_errors'] for r in rows) / ref:.2f}%  pages {len(rows)}")
        rows.sort(key=lambda r: -r[1][key])
        acc = 0.0
        for pid, s, tl, hl in rows[:top]:
            acc += s[key]
            print(f"   {pid}: err {s[key]:5d} / {s['ref_chars']:5d}  bag {s['bag_errors']:5d}  order {s['order_errors']:5d}  lines T{tl} H{hl}  share {100 * s[key] / tot:4.1f}%")
        print(f"   top {top} pages carry {100 * acc / tot:.0f}% of the errors")


main()
