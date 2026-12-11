"""The script families of the multi-script recognizers: which languages and charset each covers, and the ISO 15924 codes it reads."""

from __future__ import annotations

# language -> set-name prefix of the line packs (lines-ms-v1)
FAMILIES: dict[str, dict] = {
    # not a family recognizer: the Latin-family lines the script identifier needs as its own class (gen.id_latin)
    "latn": {"charset": "data/charset-v1.txt", "langs": {"latn": "latn"}, "rtl": False, "scripts": ["Latn", "Grek", "Cyrl"]},
    "cjk": {
        "charset": "data/charset-cjk-v1.txt",
        "langs": {"zh-Hans": "zhhans", "zh-Hant": "zhhant", "ja": "ja", "ko": "ko"},
        "rtl": False,
        "scripts": ["Hani", "Hira", "Kana", "Hang"],
    },
    "arab": {"charset": "data/charset-arab-v1.txt", "langs": {"ar": "ar", "fa": "fa", "ur": "ur"}, "rtl": True, "scripts": ["Arab"]},
    # candidate: one model for Arabic-script and Hebrew text (charset = the Arabic classes, then the Hebrew-only ones; data/charset_arhe.py)
    "arhe": {"charset": "data/charset-arhe-v1.txt", "langs": {"ar": "ar", "fa": "fa", "ur": "ur", "he": "he"}, "rtl": True,
             "scripts": ["Arab", "Hebr"]},
    # seven-segment display recognizer: plain Unicode classes; `Zsym` (ISO 15924 "Symbols") matches no Unicode script property, so every word of a
    # display takes the model's first script and one calibration curve
    "seg7": {"charset": "data/charset-seg7-v1.txt", "langs": {"seg7": "seg7"}, "rtl": False, "scripts": ["Zsym"]},
    "hebr": {"charset": "data/charset-hebr-v1.txt", "langs": {"he": "he"}, "rtl": True, "scripts": ["Hebr"]},
    "indic": {
        "charset": "data/charset-indic-v1.txt",
        "langs": {"hi": "hi", "bn": "bn", "ta": "ta", "te": "te", "gu": "gu", "pa": "pa", "kn": "kn", "ml": "ml", "or": "or"},
        "rtl": False,
        "scripts": ["Deva", "Beng", "Taml", "Telu", "Gujr", "Guru", "Knda", "Mlym", "Orya"],
    },
}
LANG_ORDER = ["zh-Hans", "zh-Hant", "ja", "ko", "ar", "fa", "ur", "he", "hi", "bn", "ta", "te", "gu", "pa", "kn", "ml", "or", "latn"]  # seeds of the dev crops
LANG_SCRIPT = {"zh-Hans": "Hani", "zh-Hant": "Hani", "ja": "Jpan", "ko": "Hang", "ar": "Arab", "fa": "Arab", "ur": "Arab", "he": "Hebr",
               "hi": "Deva", "bn": "Beng", "ta": "Taml", "te": "Telu", "gu": "Gujr", "pa": "Guru", "kn": "Knda", "ml": "Mlym", "or": "Orya"}

# (first, last, ISO 15924 code) of the letter blocks a word's dominant script is counted over
_BLOCKS = [
    (0x0590, 0x05FF, "Hebr"), (0xFB1D, 0xFB4F, "Hebr"),
    (0x0600, 0x06FF, "Arab"), (0x0750, 0x077F, "Arab"), (0x08A0, 0x08FF, "Arab"), (0xFB50, 0xFDFF, "Arab"), (0xFE70, 0xFEFF, "Arab"),
    (0x0900, 0x097F, "Deva"), (0x0980, 0x09FF, "Beng"), (0x0A00, 0x0A7F, "Guru"), (0x0A80, 0x0AFF, "Gujr"), (0x0B00, 0x0B7F, "Orya"),
    (0x0B80, 0x0BFF, "Taml"), (0x0C00, 0x0C7F, "Telu"), (0x0C80, 0x0CFF, "Knda"), (0x0D00, 0x0D7F, "Mlym"),
    (0x3041, 0x309F, "Hira"), (0x30A0, 0x30FF, "Kana"), (0x31F0, 0x31FF, "Kana"), (0xFF66, 0xFF9F, "Kana"),
    (0x1100, 0x11FF, "Hang"), (0x3130, 0x318F, "Hang"), (0xAC00, 0xD7AF, "Hang"),
    (0x2E80, 0x2FDF, "Hani"), (0x3005, 0x3007, "Hani"), (0x3400, 0x4DBF, "Hani"), (0x4E00, 0x9FFF, "Hani"), (0xF900, 0xFAFF, "Hani"),
    (0x20000, 0x323AF, "Hani"),
    (0x41, 0x5A, "Latn"), (0x61, 0x7A, "Latn"), (0xC0, 0x24F, "Latn"),
    (0x370, 0x3FF, "Grek"), (0x1F00, 0x1FFF, "Grek"), (0x400, 0x52F, "Cyrl"),
]  # fmt: skip


def script_of(ch: str) -> str | None:
    """ISO 15924 code of a letter of the family scripts; None for anything else (the container rule counts only these letters)."""
    o = ord(ch)
    for a, b, code in _BLOCKS:
        if a <= o <= b:
            return code
    return None


def dominant_script(text: str, fallback: str) -> str:
    """Script with the most letters in `text` (ties to the one met first); `fallback` (the model's first script) when none."""
    counts: dict[str, int] = {}
    for ch in text:
        s = script_of(ch)
        if s:
            counts[s] = counts.get(s, 0) + 1
    if not counts:
        return fallback
    top = max(counts.values())
    return next(s for s in counts if counts[s] == top)
