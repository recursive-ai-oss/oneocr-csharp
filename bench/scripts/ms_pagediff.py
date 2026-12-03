"""Show where a page's hypothesis differs from its truth, line by line, after the scorer's normalisation.

    python3 ms_pagediff.py DEV_ROOT RUN_ROOT SET PAGE_INDEX [--max 12]

Prints the truth lines and the hypothesis lines side by side where they are not equal, with a character-level edit summary.
"""
from __future__ import annotations

import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oneocr_bench.ms_score import normalize_ms  # noqa: E402


def main() -> None:
    root, run, name, idx = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    limit = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 12
    lang = {"zhhans": "zh-Hans", "zhhant": "zh-Hant"}.get(name.split("-")[1], name.split("-")[1])
    page = f"{name[3:]}-{int(idx):03d}"
    t = normalize_ms((root / name / "truth" / f"{page}.txt").read_text(encoding="utf-8"), lang)
    h = normalize_ms((run / name / f"{page}.txt").read_text(encoding="utf-8"), lang)
    print(f"{page}: truth lines {len(t)}, hyp lines {len(h)}")
    sm = difflib.SequenceMatcher(None, t, h, autojunk=False)
    shown = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        shown += 1
        if shown > limit:
            break
        print(f"--- {tag} truth[{i1}:{i2}] hyp[{j1}:{j2}]")
        for ln in t[i1:i2]:
            print("  T", ln)
        for ln in h[j1:j2]:
            print("  H", ln)


main()
