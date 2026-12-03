"""Builds the per-family charsets for the multi-script recognizers (CJK, Arabic script, Hebrew, Indic).

  uv run python -m data.charset_ms build    # writes data/charset-<family>-v1.txt and data/charset-ms-v1.json
  uv run python -m data.charset_ms report   # class counts per family and script

File format as charset-v1.txt: UTF-8, one entry per line, line 1 `<blank>` (the CTC blank, class 0), then one NFC code point per line.
Order: the shared Latin/digit/punctuation block first (code point order), then each script in the order listed in FAMILIES, each in code
point order. A family's file is the model contract once a model ships against it; until then the `-v1` files are drafts and may be
regenerated. After a model ships they are never edited or reordered (a different set becomes `-v2`).

Classes are single code points (not grapheme clusters): Indic conjuncts and Arabic joining are sequences of code points that the
recognizer has to emit, which keeps the output layer small and lets any text of the script be written.

Where the sets come from:
  Han       the union of the ideographs of three national standards, read from Python's own codecs: GB 2312 (6,763 hanzi), Big5 (level 1
            and 2, 13,053 hanzi) and JIS X 0208 (6,355 kanji). Together they cover the hanzi of simplified and traditional Chinese and the
            kanji of everyday Japanese text.
  Kana      Hiragana, Katakana, the prolonged sound mark, half-width katakana.
  Hangul    the 2,350 syllables of KS X 1001 (`euc_kr` codec) plus `hangul_extra.txt` (syllables outside KS X 1001 that the pinned
            Korean corpus sample uses at least 3 times); all 11,172 are available with `--all-hangul`.
  Punct     CJK and full-width punctuation (U+3000 block, U+FF01-FF5E, U+FFE0-FFE5), enclosed digits, Roman numerals, general punctuation.
  Arabic    letters of Arabic, Persian and Urdu (U+0621-064A, the Persian/Urdu extension letters), harakat, Arabic-Indic and Extended
            digits, Arabic punctuation. Presentation forms are never classes (they are folded to base letters, see bench/ scorer notes);
            ZWNJ, ZWJ and bidi marks are not classes (no ink), they are removed from truth text before it is drawn or scored.
  Hebrew    letters including final forms, maqaf, geresh and gershayim, the Yiddish ligature digraphs. Niqqud (points) are not classes:
            ordinary documents are unpointed, so truth is unpointed and the scorer drops points from every engine alike.
  Indic     per script: independent vowels, consonants, vowel signs, virama, anusvara, visarga, nukta, candrabindu, digits, danda, the
            script's own currency and fraction signs. Vedic accent and extension ranges are left out.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).parent
BLANK = "<blank>"


def _keep(cp: int) -> bool:
    if cp == 0x20:  # the space is the first real class, as in charset-v1
        return True
    ch = chr(cp)
    cat = unicodedata.category(ch)
    return cat[0] in "LMNPS" and cat not in ("Cn", "Co", "Cs") and unicodedata.normalize("NFC", ch) == ch


def rng(*spans: tuple[int, int]) -> list[str]:
    return [chr(c) for lo, hi in spans for c in range(lo, hi + 1) if _keep(c)]


def codec_chars(codec: str, leads: range, trails: range, ideographs_only: bool = True) -> set[str]:
    out = set()
    for lead in leads:
        for trail in trails:
            try:
                s = bytes([lead, trail]).decode(codec)
            except UnicodeDecodeError:
                continue
            if len(s) == 1 and _keep(ord(s)) and (not ideographs_only or 0x3400 <= ord(s) <= 0x9FFF or 0x20000 <= ord(s) <= 0x2FA1F):
                out.add(s)
    return out


def han_full() -> set[str]:
    """Every ideograph of the three standards (about 16k): the uncut draft."""
    gb = codec_chars("gb2312", range(0xB0, 0xF8), range(0xA1, 0xFF))
    big5 = codec_chars("big5", range(0xA4, 0xFA), range(0x40, 0xFF))
    jis = codec_chars("shift_jis", list(range(0x88, 0xA0)) + list(range(0xE0, 0xEB)), range(0x40, 0xFD))
    return gb | big5 | jis


def corpus_classes() -> set[str]:
    """Characters of the per-language lists that cover 99.99% of the non-ASCII corpus text (data/cjk_corpus_classes.txt, written by ms_stats)."""
    p = HERE / "cjk_corpus_classes.txt"
    return {c for line in p.read_text(encoding="utf-8").splitlines() if not line.startswith("#") for c in line.split("\t", 1)[-1] if _keep(ord(c))} if p.exists() else set()


def han() -> set[str]:
    """The ideograph classes: the frequent level of each national standard (GB 2312 level 1, Big5 frequently used, JIS X 0208 level 1) plus
    whatever the per-language corpus lists need for 99.99% coverage. This keeps the CJK output layer near 10k classes."""
    gb1 = codec_chars("gb2312", range(0xB0, 0xD8), range(0xA1, 0xFF))
    big5 = codec_chars("big5", range(0xA4, 0xC6), range(0x40, 0xFF)) | codec_chars("big5", [0xC6], range(0x40, 0x7F))
    jis1 = codec_chars("euc_jp", range(0xB0, 0xD0), range(0xA1, 0xFF))
    corpus = {c for c in corpus_classes() if 0x3400 <= ord(c) <= 0x9FFF or 0x20000 <= ord(c) <= 0x2FA1F}
    return gb1 | big5 | jis1 | corpus


def hangul(all_syllables: bool) -> set[str]:
    if all_syllables:
        return set(rng((0xAC00, 0xD7A3)))
    ks = codec_chars("euc_kr", range(0xB0, 0xC9), range(0xA1, 0xFF), ideographs_only=False)
    extra = HERE / "hangul_extra.txt"
    more = set(extra.read_text(encoding="utf-8").split()) if extra.exists() else set()
    return ks | more


# Shared by every family: ASCII, the punctuation and currency documents mix into any script.
COMMON = rng((0x20, 0x7E), (0x00A0, 0x00A0), (0x00A7, 0x00A7), (0x00A9, 0x00A9), (0x00AB, 0x00AB), (0x00AE, 0x00AE), (0x00B0, 0x00B1),
             (0x00B7, 0x00B7), (0x00BB, 0x00BB), (0x00D7, 0x00D7), (0x00F7, 0x00F7), (0x2013, 0x2014), (0x2018, 0x201E), (0x2020, 0x2022),
             (0x2026, 0x2026), (0x2030, 0x2030), (0x20A8, 0x20A8), (0x20A9, 0x20A9), (0x20AA, 0x20AA), (0x20AC, 0x20AC), (0x20B9, 0x20B9),
             (0x2116, 0x2116), (0x2122, 0x2122), (0x2190, 0x2193), (0x2212, 0x2212), (0x00A2, 0x00A5))
COMMON = sorted(set(COMMON) - {"\u00a0"}, key=ord)  # no-break space reads as a space


def scripts(all_hangul: bool = False) -> dict[str, dict[str, list[str]]]:
    """family -> ISO 15924 code -> sorted class list (beyond COMMON)."""
    hani = sorted(han(), key=ord)
    cjk_punct = rng((0x3000, 0x303F), (0xFF01, 0xFF5E), (0xFFE0, 0xFFE5), (0x2460, 0x2473), (0x2160, 0x216B), (0x2170, 0x217B),
                    (0x25A0, 0x25CF), (0x2605, 0x2606), (0x203B, 0x203B), (0x2025, 0x2025), (0x2032, 0x2033), (0x2103, 0x2103),
                    (0x00B2, 0x00B3), (0x2227, 0x2228), (0x2260, 0x2261), (0x2264, 0x2265), (0x30FB, 0x30FB), (0x2027, 0x2027), (0x2500, 0x2500), (0x2015, 0x2015), (0x2010, 0x2010),
                    (0xFF61, 0xFF65), (0x266A, 0x266A), (0x226A, 0x226B), (0x2194, 0x2194), (0x223C, 0x223C), (0x2640, 0x2642), (0x318D, 0x318D))
    cjk_punct = [c for c in cjk_punct if c not in {"\u3000"} and c not in COMMON]
    hira = rng((0x3041, 0x3096), (0x309D, 0x309E))
    kata = rng((0x30A1, 0x30FA), (0x30FC, 0x30FE), (0xFF66, 0xFF9F), (0x31F0, 0x31FF))
    jamo = rng((0x3131, 0x3163))
    hang = sorted(hangul(all_hangul) | set(jamo), key=ord)
    arab = rng((0x0621, 0x063A), (0x0641, 0x064A), (0x064B, 0x0652), (0x0660, 0x066D), (0x0670, 0x0670), (0x067E, 0x067E), (0x0686, 0x0686),
               (0x0698, 0x0698), (0x06A9, 0x06A9), (0x06AF, 0x06AF), (0x06BE, 0x06BE), (0x06C1, 0x06C3), (0x06CC, 0x06CC), (0x06D2, 0x06D3),
               (0x0679, 0x0679), (0x0688, 0x0688), (0x0691, 0x0691), (0x06BA, 0x06BA), (0x06C0, 0x06C0), (0x06F0, 0x06F9), (0x060C, 0x060C),
               (0x061B, 0x061B), (0x061F, 0x061F), (0x06D4, 0x06D4), (0x0629, 0x0629), (0x06A4, 0x06A4), (0x06B1, 0x06B1), (0x06BB, 0x06BB),
               (0x06C6, 0x06C6), (0x06C7, 0x06C7), (0x06CB, 0x06CB), (0x06CD, 0x06CD), (0x06D5, 0x06D5), (0x0640, 0x0640), (0x0654, 0x0655),
               (0x066B, 0x066D), (0x0600, 0x0600))
    arab = [c for c in arab if c not in COMMON and unicodedata.category(c) != "Cf"]
    hebr = rng((0x05D0, 0x05EA), (0x05BE, 0x05BE), (0x05F0, 0x05F4))
    ind = {
        "Deva": rng((0x0901, 0x0903), (0x0904, 0x0939), (0x093C, 0x094D), (0x0950, 0x0950), (0x0958, 0x0963), (0x0964, 0x0970), (0x0972, 0x097F)),
        "Beng": rng((0x0981, 0x0983), (0x0985, 0x098C), (0x098F, 0x0990), (0x0993, 0x09A8), (0x09AA, 0x09B0), (0x09B2, 0x09B2), (0x09B6, 0x09B9),
                    (0x09BC, 0x09C4), (0x09C7, 0x09C8), (0x09CB, 0x09CE), (0x09D7, 0x09D7), (0x09DC, 0x09DD), (0x09DF, 0x09E3), (0x09E6, 0x09FD)),
        "Guru": rng((0x0A01, 0x0A03), (0x0A05, 0x0A0A), (0x0A0F, 0x0A10), (0x0A13, 0x0A28), (0x0A2A, 0x0A30), (0x0A32, 0x0A33), (0x0A35, 0x0A36),
                    (0x0A38, 0x0A39), (0x0A3C, 0x0A3C), (0x0A3E, 0x0A42), (0x0A47, 0x0A48), (0x0A4B, 0x0A4D), (0x0A51, 0x0A51), (0x0A59, 0x0A5C),
                    (0x0A5E, 0x0A5E), (0x0A66, 0x0A76)),
        "Gujr": rng((0x0A81, 0x0A83), (0x0A85, 0x0A8D), (0x0A8F, 0x0A91), (0x0A93, 0x0AA8), (0x0AAA, 0x0AB0), (0x0AB2, 0x0AB3), (0x0AB5, 0x0AB9),
                    (0x0ABC, 0x0AC5), (0x0AC7, 0x0AC9), (0x0ACB, 0x0ACD), (0x0AD0, 0x0AD0), (0x0AE0, 0x0AE3), (0x0AE6, 0x0AF1)),
        "Orya": rng((0x0B01, 0x0B03), (0x0B05, 0x0B0C), (0x0B0F, 0x0B10), (0x0B13, 0x0B28), (0x0B2A, 0x0B30), (0x0B32, 0x0B33), (0x0B35, 0x0B39),
                    (0x0B3C, 0x0B44), (0x0B47, 0x0B48), (0x0B4B, 0x0B4D), (0x0B55, 0x0B57), (0x0B5C, 0x0B5D), (0x0B5F, 0x0B63), (0x0B66, 0x0B77)),
        "Taml": rng((0x0B82, 0x0B83), (0x0B85, 0x0B8A), (0x0B8E, 0x0B90), (0x0B92, 0x0B95), (0x0B99, 0x0B9A), (0x0B9C, 0x0B9C), (0x0B9E, 0x0B9F),
                    (0x0BA3, 0x0BA4), (0x0BA8, 0x0BAA), (0x0BAE, 0x0BB9), (0x0BBE, 0x0BC2), (0x0BC6, 0x0BC8), (0x0BCA, 0x0BCD), (0x0BD0, 0x0BD0),
                    (0x0BD7, 0x0BD7), (0x0BE6, 0x0BFA)),
        "Telu": rng((0x0C00, 0x0C0C), (0x0C0E, 0x0C10), (0x0C12, 0x0C28), (0x0C2A, 0x0C39), (0x0C3C, 0x0C44), (0x0C46, 0x0C48), (0x0C4A, 0x0C4D),
                    (0x0C55, 0x0C56), (0x0C58, 0x0C5A), (0x0C5D, 0x0C5D), (0x0C60, 0x0C63), (0x0C66, 0x0C6F), (0x0C77, 0x0C7F)),
        "Knda": rng((0x0C80, 0x0C83), (0x0C85, 0x0C8C), (0x0C8E, 0x0C90), (0x0C92, 0x0CA8), (0x0CAA, 0x0CB3), (0x0CB5, 0x0CB9), (0x0CBC, 0x0CC4),
                    (0x0CC6, 0x0CC8), (0x0CCA, 0x0CCD), (0x0CD5, 0x0CD6), (0x0CDD, 0x0CDE), (0x0CE0, 0x0CE3), (0x0CE6, 0x0CEF), (0x0CF1, 0x0CF3)),
        "Mlym": rng((0x0D00, 0x0D0C), (0x0D0E, 0x0D10), (0x0D12, 0x0D44), (0x0D46, 0x0D48), (0x0D4A, 0x0D4F), (0x0D54, 0x0D63), (0x0D66, 0x0D7F)),
    }
    return {
        "cjk": {"Hani": hani, "Hira": hira, "Kana": kata, "Hang": hang, "Zyyy": cjk_punct},
        "arab": {"Arab": arab},
        "hebr": {"Hebr": hebr},
        "indic": ind,
    }


def family_classes(family: str, all_hangul: bool = False) -> list[tuple[str, str]]:
    """(class, ISO 15924 code) in file order after the blank; the shared block is tagged `Zyyy`/`Latn`."""
    out: list[tuple[str, str]] = [(c, "Latn" if c.isalpha() else "Zyyy") for c in COMMON]
    seen = set(COMMON)
    for code, chars in scripts(all_hangul)[family].items():
        for c in chars:
            if c not in seen:
                seen.add(c)
                out.append((c, code))
    return out


def build(all_hangul: bool = False) -> None:
    info = {}
    for fam in ("cjk", "arab", "hebr", "indic"):
        cls = family_classes(fam, all_hangul)
        write(HERE / f"charset-{fam}-v1.txt", [c for c, _ in cls])
        counts: dict[str, int] = {}
        for _, s in cls:
            counts[s] = counts.get(s, 0) + 1
        info[fam] = {"classes_with_blank": len(cls) + 1, "by_script": counts}
    for code, chars in scripts()["indic"].items():  # one-script files, for the one-model-per-script variant
        write(HERE / f"charset-{code.lower()}-v1.txt", COMMON + [c for c in chars if c not in COMMON])
        info[code.lower()] = {"classes_with_blank": 1 + len(set(COMMON) | set(chars))}
    (HERE / "charset-ms-v1.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=1))


def write(path: Path, classes: list[str]) -> None:
    assert len(set(classes)) == len(classes) and all(len(c) == 1 for c in classes)
    path.write_text("\n".join([BLANK] + classes) + "\n", encoding="utf-8")


def load(path: str | Path) -> list[str]:
    entries = Path(path).read_text(encoding="utf-8").split("\n")
    if entries and entries[-1] == "":
        entries.pop()
    assert entries[0] == BLANK and len(set(entries)) == len(entries)
    return entries


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd in ("build", "report"):
        build("--all-hangul" in sys.argv)
