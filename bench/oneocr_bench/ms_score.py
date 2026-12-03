"""Scorer for the multi-script sets (scorer `ms1`): per-script CER, WER for spaced scripts, logical reading order, ECE per script.

    python -m oneocr_bench.ms_score --truth SET_DIR/truth --hyp HYP_DIR --lang ar [--json OUT]
    python -m oneocr_bench.ms_score table --truth-root DEV_DIR --hyp-root HYP_ROOT [--json OUT]

Text is compared as NFC logical-order text after one normalisation, applied to truth and hypothesis alike, so no engine is charged for a
rendering choice:
  * typographic quotes and dashes fold to ASCII (as scorer v3); full-width ASCII forms (U+FF01-FF5E, U+3000) fold to half-width;
  * format characters with no ink (zero-width joiners, bidi marks) are removed;
  * Arabic script: presentation forms (U+FB50-FDFF, U+FE70-FEFF) fold to base letters (NFKC), tatweel, harakat and Quranic marks are removed,
    Arabic yeh and kaf fold to Persian yeh and kaf (a font and keyboard choice that changes no ink in initial and medial forms);
  * Hebrew: points and cantillation marks are removed (documents are unpointed), presentation forms fold to base letters;
  * every decimal digit of any script folds to its ASCII digit (the digit script is a rendering choice, the value is the content);
  * whitespace collapses; for scripts that do not separate words (Chinese, Japanese) all whitespace is removed.

Metrics, micro-averaged over pages (a missing hypothesis counts as empty):
  cer      spaced scripts: the Latin scorer's order-free CER (words paired by edit distance, leftovers count in full).
           unspaced scripts (zh, ja): the whole page as one character sequence, Levenshtein distance / truth characters, so it includes
           ordering and line-break errors (there are no word units to pair).
  wer      spaced scripts only (ko, ar, fa, ur, he, Indic): the Latin scorer's order-free WER. Not defined for zh and ja.
  order    spaced: word-sequence edit distance / truth words (includes recognition errors, as on the Latin sets). unspaced: the part of the
           sequence CER that a bag of characters does not explain, (sequence edit - bag distance) / truth characters.
  cer_seq  the sequence CER for every script, for comparing the two definitions.
  cer_script / cer_other  the sequence CER on the characters of the page's script alone and on everything else (Latin, digits,
           punctuation), both strings filtered the same way; on mixed pages they show where the errors are.
  ece      15 equal-width bins over the hypothesis units (words for spaced scripts, lines for unspaced) that carry a confidence, correct =
           the unit equals a truth unit exactly; present when every page has a sidecar `<id>.json` with `words` (or `lines`) holding text and
           `confidence`.
Reading order of vertical pages is the truth's column order (right to left); nothing in the metrics is special-cased for it.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from .score import FOLD, content_errors, ece_summary, word_outcomes

UNSPACED = {"zh-Hans", "zh-Hant", "ja"}
ARABIC = {"ar", "fa", "ur"}
FORMAT = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
ARAB_PRES = re.compile("[\ufb50-\ufdff\ufe70-\ufeff]")
ARAB_MARKS = re.compile("[\u0640\u064b-\u065f\u0670\u06d6-\u06ed]")
HEB_MARKS = re.compile("[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]")
HEB_PRES = re.compile("[\ufb1d-\ufb4f]")
FULLWIDTH = {c: c - 0xFEE0 for c in range(0xFF01, 0xFF5F)}
FULLWIDTH[0x3000] = 0x20
BLOCKS = {
    "zh-Hans": [(0x3000, 0x303F), (0x3040, 0x30FF), (0x3400, 0x9FFF), (0xFF00, 0xFFEF)], "zh-Hant": [(0x3000, 0x303F), (0x3400, 0x9FFF), (0xFF00, 0xFFEF)],
    "ja": [(0x3000, 0x303F), (0x3040, 0x30FF), (0x3400, 0x9FFF), (0xFF00, 0xFFEF)], "ko": [(0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF)],
    "ar": [(0x0600, 0x06FF)], "fa": [(0x0600, 0x06FF)], "ur": [(0x0600, 0x06FF)], "he": [(0x0590, 0x05FF)],
    "hi": [(0x0900, 0x097F)], "bn": [(0x0980, 0x09FF)], "pa": [(0x0A00, 0x0A7F)], "gu": [(0x0A80, 0x0AFF)], "or": [(0x0B00, 0x0B7F)],
    "ta": [(0x0B80, 0x0BFF)], "te": [(0x0C00, 0x0C7F)], "kn": [(0x0C80, 0x0CFF)], "ml": [(0x0D00, 0x0D7F)],
}


def normalize_ms(text: str, lang: str) -> list[str]:
    """Normalised lines (empty lines dropped)."""
    t = unicodedata.normalize("NFC", text).translate(FOLD).replace("\ufb01", "fi").replace("\ufb02", "fl")
    t = t.translate(FULLWIDTH)
    t = FORMAT.sub("", t)
    if lang in ARABIC:
        t = ARAB_PRES.sub(lambda m: unicodedata.normalize("NFKC", m.group()), t)
        t = ARAB_MARKS.sub("", t).replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")
    if lang == "he":
        t = HEB_PRES.sub(lambda m: unicodedata.normalize("NFKD", m.group()), t)
        t = HEB_MARKS.sub("", t)
    t = "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in t)
    lines = []
    for ln in t.split("\n"):
        ln = " ".join(ln.split())
        if lang in UNSPACED:
            ln = ln.replace(" ", "")
        if ln:
            lines.append(ln)
    return lines


def in_script(ch: str, lang: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in BLOCKS[lang])


def page_scores(truth: str, hyp: str, lang: str) -> dict:
    tl, hl = normalize_ms(truth, lang), normalize_ms(hyp, lang)
    spaced = lang not in UNSPACED
    tw = [w for ln in tl for w in ln.split()]
    hw = [w for ln in hl for w in ln.split()]
    ts, hs = "".join(tl).replace(" ", ""), "".join(hl).replace(" ", "")
    seq = Levenshtein.distance(ts, hs)
    out = {"ref_chars": len(ts), "ref_words": len(tw), "seq_errors": seq}
    bag = max(sum((Counter(ts) - Counter(hs)).values()), sum((Counter(hs) - Counter(ts)).values()))
    out["bag_errors"] = bag
    if spaced:
        ce, we, _, _ = content_errors(tw, hw)
        out.update(char_errors=ce, word_errors=we, order_errors=Levenshtein.distance(tw, hw))
    else:
        out.update(char_errors=seq, word_errors=0, order_errors=max(0, seq - bag))
    a, b = "".join(c for c in ts if in_script(c, lang)), "".join(c for c in hs if in_script(c, lang))
    out.update(script_chars=len(a), script_errors=Levenshtein.distance(a, b))
    a, b = "".join(c for c in ts if not in_script(c, lang)), "".join(c for c in hs if not in_script(c, lang))
    out.update(other_chars=len(a), other_errors=Levenshtein.distance(a, b))
    return out


def score_dir(truth_dir: Path, hyp_dir: Path, lang: str, present_only: bool = False) -> dict:
    """`present_only` scores just the pages the engine produced output for (a subset run); otherwise a missing page counts as empty."""
    spaced = lang not in UNSPACED
    tot: Counter = Counter()
    conf: list[float] = []
    status: list[str] = []
    have_conf = True
    n = 0
    for t in sorted(truth_dir.glob("*.txt")):
        h = hyp_dir / t.name
        if present_only and not h.exists():
            continue
        text = h.read_text(encoding="utf-8", errors="replace") if h.exists() else ""
        ttxt = t.read_text(encoding="utf-8")
        tot.update(page_scores(ttxt, text, lang))
        n += 1
        side = hyp_dir / f"{t.stem}.json"
        if not side.exists():
            have_conf = False
            continue
        units = json.loads(side.read_text()).get("words" if spaced else "lines") or []
        if any("text" not in u or u.get("confidence", u.get("conf")) is None for u in units):
            have_conf = False
        if have_conf:
            tl = normalize_ms(ttxt, lang)
            ref = [w for ln in tl for w in ln.split()] if spaced else tl
            hyp_txt, hc = [], []
            for u in units:
                c = float(u.get("confidence", u.get("conf")))
                toks = normalize_ms(u["text"], lang)
                for w in ([w for ln in toks for w in ln.split()] if spaced else ["".join(toks)]):
                    if w:
                        hyp_txt.append(w)
                        hc.append(c)
            conf += hc
            status += word_outcomes(ref, hyp_txt)
    r = {"pages": n, "lang": lang, "cer": tot["char_errors"] / max(tot["ref_chars"], 1), "cer_seq": tot["seq_errors"] / max(tot["ref_chars"], 1),
         "order": (tot["order_errors"] / max(tot["ref_words"], 1)) if spaced else tot["order_errors"] / max(tot["ref_chars"], 1),
         "wer": tot["word_errors"] / max(tot["ref_words"], 1) if spaced else None,
         "cer_script": tot["script_errors"] / max(tot["script_chars"], 1),
         "cer_other": tot["other_errors"] / tot["other_chars"] if tot["other_chars"] else None,
         "ref_chars": tot["ref_chars"], "ref_words": tot["ref_words"]}
    if have_conf and conf:
        r["ece"] = ece_summary(conf, status)
    return r


def pct(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:.2f}"


def table(a) -> None:
    from .ms_sets import root_sets

    rows = ["| set | CER % | WER % | order % | CER seq % | CER script % | pages |", "|---|---|---|---|---|---|---|"]
    out = {}
    for name, (lang, _cat) in root_sets(a.truth_root).items():
        td = Path(a.truth_root) / name / "truth"
        hd = Path(a.hyp_root) / name
        if not td.exists() or not hd.exists():
            continue
        r = score_dir(td, hd, lang, a.present_only)
        out[name] = r
        rows.append(f"| {name} | {pct(r['cer'])} | {pct(r['wer'])} | {pct(r['order'])} | {pct(r['cer_seq'])} | {pct(r['cer_script'])} | {r['pages']} |")
    print("\n".join(rows))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def selftest(root: Path) -> None:
    """Truth against itself must score 0, against nothing 1, against a copy with a known share of characters replaced about that share;
    folded renderings (Arabic presentation forms, other digit scripts, full-width forms) must cost nothing."""
    import random
    import tempfile

    cases = {"ms-ar-clean": "ar", "ms-he-mixed": "he", "ms-hi-scan": "hi", "ms-ko-clean": "ko", "ms-zhhans-clean": "zh-Hans", "ms-ja-vertical": "ja"}
    rng = random.Random(7)
    for name, lang in cases.items():
        td = root / name / "truth"
        with tempfile.TemporaryDirectory() as tmp:
            same, noisy = Path(tmp) / "same", Path(tmp) / "noisy"
            same.mkdir()
            noisy.mkdir()
            for t in sorted(td.glob("*.txt")):
                s = t.read_text(encoding="utf-8")
                (same / t.name).write_text(s, encoding="utf-8")
                pool = [c for c in s if not c.isspace()]
                (noisy / t.name).write_text("".join(rng.choice(pool) if (not c.isspace() and rng.random() < 0.05) else c for c in s), encoding="utf-8")
            r0, r1, r2 = (score_dir(td, d, lang) for d in (same, Path(tmp) / "missing", noisy))
            assert r0["cer"] == 0 and r0["order"] == 0 and (r0["wer"] in (0, None)), (name, r0)
            assert abs(r1["cer"] - 1.0) < 1e-9, (name, r1)
            assert 0.02 < r2["cer"] < 0.08, (name, r2)
            print(f"{name}: same cer {r0['cer']:.4f}, empty {r1['cer']:.4f}, 5% substitutions {r2['cer']:.4f} (wer {r2['wer']}, order {r2['order']:.4f})")
    # renderings that must fold
    assert normalize_ms("١٢٣ ﺍﻟﻣطر", "ar") == normalize_ms("123 المطر", "ar")
    assert normalize_ms("ＡＢ１ あ", "ja") == normalize_ms("AB1あ", "ja")
    assert normalize_ms("שָׁלוֹם", "he") == normalize_ms("שלום", "he")
    assert normalize_ms("१२३", "hi") == ["123"]
    print("normalisation folds: ok")


def main() -> None:
    import argparse

    argv = sys.argv[1:]
    ap = argparse.ArgumentParser()
    if argv and argv[0] == "selftest":
        selftest(Path(argv[1]))
        return
    if argv and argv[0] == "table":
        ap.add_argument("cmd")
        ap.add_argument("--truth-root", required=True)
        ap.add_argument("--hyp-root", required=True)
        ap.add_argument("--json")
        ap.add_argument("--present-only", action="store_true")
        table(ap.parse_args(argv))
        return
    ap.add_argument("--truth", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    r = score_dir(Path(a.truth), Path(a.hyp), a.lang)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
