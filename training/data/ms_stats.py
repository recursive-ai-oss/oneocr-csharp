"""Character statistics of the multi-script corpora against the family charsets.

  uv run python -m data.ms_stats [--hangul-extra]

Prints, per language, the share of letter/mark/digit characters of the training paragraphs the family charset covers and the commonest
characters it lacks; with --hangul-extra writes data/hangul_extra.txt (Hangul syllables outside KS X 1001 that the Korean training
paragraphs use at least 3 times) and, for every family, the number of classes needed for a coverage target (frequency-ordered).
"""

from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from data import charset_ms
from gen.ms_text import LANGS, corpus_dir

HERE = Path(__file__).parent


def counts(lang: str) -> Counter:
    c: Counter = Counter()
    with open(corpus_dir() / f"{LANGS[lang].corpus}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "train":
                c.update(ch for ch in unicodedata.normalize("NFC", r["text"]) if not unicodedata.category(ch).startswith("C"))
    return c


def is_han(ch: str) -> bool:
    return 0x3400 <= ord(ch) <= 0x9FFF or 0x20000 <= ord(ch) <= 0x2FA1F


def cjk_corpus(target: float = 0.9999) -> None:
    """Writes data/cjk_corpus_classes.txt: per language, the commonest ideographs that make up `target` of its ideograph occurrences in the
    training paragraphs (the dev and sealed article splits are not read)."""
    lines = [f"# ideographs covering {target} of the training-text ideograph occurrences per language; written by data.ms_stats --cjk-corpus"]
    for code in ("zh-Hans", "zh-Hant", "ja", "ko"):
        c = counts(code)
        han = [(ch, n) for ch, n in c.most_common() if is_han(ch)]
        total, acc, keep = sum(n for _, n in han), 0, []
        for ch, n in han:
            if acc / total >= target:
                break
            acc += n
            keep.append(ch)
        lines.append(f"{code}\t{''.join(keep)}")
        print(code, "ideograph occurrences", total, "distinct", len(han), "kept", len(keep), flush=True)
    (HERE / "cjk_corpus_classes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    charset_ms.build()


def main() -> None:
    if "--cjk-corpus" in sys.argv:
        cjk_corpus()
    if "--hangul-extra" in sys.argv:
        ks = charset_ms.hangul(False)
        c = counts("ko")
        extra = sorted(ch for ch, n in c.items() if 0xAC00 <= ord(ch) <= 0xD7A3 and ch not in ks and n >= 3)
        (HERE / "hangul_extra.txt").write_text(" ".join(extra) + "\n", encoding="utf-8")
        print("hangul extra", len(extra))
        charset_ms.build()
    report = {}
    for code, lang in LANGS.items():
        cs = set(charset_ms.load(HERE / f"charset-{lang.family}-v1.txt")[1:])
        c = counts(code)
        total = sum(c.values())
        cov = sum(n for ch, n in c.items() if ch in cs)
        missing = [(ch, n) for ch, n in c.most_common() if ch not in cs][:25]
        own = sorted((n for ch, n in c.items() if ch in cs and not ch.isascii()), reverse=True)
        need = {}
        acc, k = 0, 0
        tot_own = sum(own) or 1
        for target in (0.99, 0.999, 0.9999):
            while acc / tot_own < target and k < len(own):
                acc += own[k]
                k += 1
            need[str(target)] = k
        report[code] = {"chars": total, "coverage": round(cov / total, 5), "missing_top": missing, "non_ascii_classes_used": len(own),
                        "classes_for_share_of_non_ascii_text": need}
        print(code, report[code]["coverage"], need, "".join(ch for ch, _ in missing[:12]), flush=True)
    (HERE / "ms_stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
