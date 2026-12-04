"""Word-level error anatomy of a page-level run on Indic sets: what the engine's wrong words are, in the scorer's own pairing.

    uv run python -m eval.indic_page_errors TRUTH_ROOT RUN_ROOT SET[,SET...] [--json OUT.json]

For every set it pairs the hypothesis words with the truth words the way the benchmark scorer does (identical words cancel, the rest
are paired closest first), then splits the truth words into: read exactly; read wrongly (paired with a different word) and, within
those, words with one or two character errors, words that are mostly wrong (edit distance over half the word: a merge, split or wrong
box rather than a misread), and truth words with no hypothesis word left (missed). The characters of the one-or-two-error pairs are then
classified by kind of mark with eval.indic_errors, so the breakdown says whether vowel signs, conjunct links, anusvara or plain
consonants are lost on real pages. The benchmark directory is imported from the repository's `bench/`.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
from oneocr_bench.ms_score import normalize_ms  # noqa: E402

from eval.indic_errors import analyse  # noqa: E402


def pair(ref: list[str], hyp: list[str]) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """(paired wrong words, missed truth words, extra hypothesis words), pairing as the scorer's word_outcomes does."""
    rc, hc = Counter(ref), Counter(hyp)
    left_r = list((rc - hc).elements())
    left_h = list((hc - rc).elements())
    pairs: list[tuple[str, str]] = []
    if left_r and left_h:
        d = cdist(left_r, left_h, scorer=Levenshtein.distance)
        ur: set[int] = set()
        uh: set[int] = set()
        for flat in np.argsort(d, axis=None, kind="stable"):
            i, k = divmod(int(flat), len(left_h))
            if i in ur or k in uh:
                continue
            ur.add(i)
            uh.add(k)
            pairs.append((left_r[i], left_h[k]))
            if len(ur) == len(left_r) or len(uh) == len(left_h):
                break
        missed = [w for i, w in enumerate(left_r) if i not in ur]
        extra = [w for k, w in enumerate(left_h) if k not in uh]
    else:
        missed, extra = left_r, left_h
    return pairs, missed, extra


def main() -> None:
    root, run, sets = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    res = {}
    for name in sets:
        lang = name.split("-")[1]
        n_ref = exact = 0
        near: list[tuple[str, str]] = []
        far: list[tuple[str, str]] = []
        missed: list[str] = []
        extra: list[str] = []
        for t in sorted((root / name / "truth").glob("*.txt")):
            h = run / name / t.name
            ref = [w for ln in normalize_ms(t.read_text(encoding="utf-8"), lang) for w in ln.split()]
            hyp = [w for ln in normalize_ms(h.read_text(encoding="utf-8") if h.exists() else "", lang) for w in ln.split()]
            pairs, ms, ex = pair(ref, hyp)
            n_ref += len(ref)
            exact += len(ref) - len(pairs) - len(ms)
            for r, p in pairs:
                (near if Levenshtein.distance(r, p) <= max(2, len(r) // 4) else far).append((r, p))
            missed += ms
            extra += ex
        a = analyse([r for r, _ in near], [p for _, p in near]) if near else None
        res[name] = {"truth_words": n_ref, "exact": exact, "wrong_near": len(near), "wrong_far": len(far), "missed": len(missed), "extra": len(extra),
                     "near_by_kind": {k: [v["deleted"], v["substituted"]] for k, v in a["by_kind"].items()} if a else {},
                     "near_pairs": a["top_pairs"][:12] if a else [], "far_examples": [list(x) for x in far[:12]], "missed_examples": missed[:12]}
        print(f"{name}: {n_ref} truth words, exact {100 * exact / n_ref:.1f}%, wrong-near {100 * len(near) / n_ref:.1f}%, wrong-far {100 * len(far) / n_ref:.1f}%, "
              f"missed {100 * len(missed) / n_ref:.1f}%, extra hyp words {100 * len(extra) / n_ref:.1f}%")
        if a:
            tot = sum(sum(v) for v in res[name]["near_by_kind"].values())
            print("   near-miss characters (deleted+substituted): " + ", ".join(f"{k} {sum(v)} ({100 * sum(v) / tot:.0f}%)"
                  for k, v in sorted(res[name]["near_by_kind"].items(), key=lambda kv: -sum(kv[1]))[:6]))
    if out_json:
        Path(out_json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
