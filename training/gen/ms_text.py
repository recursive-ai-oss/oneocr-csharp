"""Corpus sampler for the multi-script line and page generators.

Reads the cleaned Wikipedia paragraphs of data/wiki.py and draws text of the kinds documents hold: running prose, numbers and dates in the
script's own digits, prose with Latin words and figures inside it (so right-to-left lines carry left-to-right runs), short labels, and
uniform draws over every class of the charset (so rare ideographs and signs appear in training even though prose rarely uses them).

Truth rule shared by every generator: the label of a line is the text that was drawn with its format characters removed (zero-width
joiners and non-joiners, bidi marks), because those have no ink; Hebrew points are removed before drawing (documents are unpointed);
the text is NFC. Every label is the string the generator drew, never an OCR reading.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from data import charset_ms

HERE = Path(__file__).resolve().parents[1]
FORMAT_CHARS = {chr(c) for c in (*range(0x200B, 0x2010), *range(0x202A, 0x202F), *range(0x2060, 0x2065), *range(0x2066, 0x206A), 0xFEFF)}
ZW_KEEP_FOR_DRAW = {"\u200c", "\u200d"}  # drawn (they change joining), removed from the label
HEBREW_POINTS = re.compile("[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]")
ASCII_DIGITS = "0123456789"
DIGITS = {
    "arabic_indic": "٠١٢٣٤٥٦٧٨٩", "extended": "۰۱۲۳۴۵۶۷۸۹", "deva": "०१२३४५६७८९", "beng": "০১২৩৪৫৬৭৮৯", "guru": "੦੧੨੩੪੫੬੭੮੯",
    "gujr": "૦૧૨૩૪૫૬૭૮૯", "orya": "୦୧୨୩୪୫୬୭୮୯", "taml": "௦௧௨௩௪௫௬௭௮௯", "telu": "౦౧౨౩౪౫౬౭౮౯", "knda": "೦೧೨೩೪೫೬೭೮೯",
    "mlym": "൦൧൨൩൪൫൬൭൮൯", "fullwidth": "０１２３４５６７８９", "han": "〇一二三四五六七八九",
}


@dataclass(frozen=True)
class Lang:
    code: str          # label used in manifests (BCP 47 style)
    corpus: str        # file stem under $ONEOCR_TEXT_ROOT/ms
    group: str         # font group (key of `scripts` in font_families_ms.yaml)
    family: str        # charset family: cjk, arab, hebr, indic
    script: str        # ISO 15924
    spaced: bool       # words are separated by spaces (WER is defined)
    rtl: bool
    digit_style: str | None = None   # native digit set (key of DIGITS) and its probability
    digit_p: float = 0.0
    vertical_p: float = 0.0          # share of lines set vertically in training sets
    tag: str = ""                    # language tag for the shaper


LANGS: dict[str, Lang] = {l.code: l for l in [
    Lang("zh-Hans", "zh-Hans", "hans", "cjk", "Hans", False, False, tag="zh-Hans"),
    Lang("zh-Hant", "zh-Hant", "hant", "cjk", "Hant", False, False, vertical_p=0.15, tag="zh-Hant"),
    Lang("ja", "ja", "jpan", "cjk", "Jpan", False, False, vertical_p=0.2, tag="ja"),
    Lang("ko", "ko", "kore", "cjk", "Kore", True, False, tag="ko"),
    Lang("ar", "ar", "arab", "arab", "Arab", True, True, "arabic_indic", 0.4, tag="ar"),
    Lang("fa", "fa", "arab", "arab", "Arab", True, True, "extended", 0.7, tag="fa"),
    Lang("ur", "ur", "arab", "arab", "Arab", True, True, "extended", 0.6, tag="ur"),
    Lang("he", "he", "hebr", "hebr", "Hebr", True, True, tag="he"),
    Lang("hi", "hi", "deva", "indic", "Deva", True, False, "deva", 0.15, tag="hi"),
    Lang("bn", "bn", "beng", "indic", "Beng", True, False, "beng", 0.5, tag="bn"),
    Lang("ta", "ta", "taml", "indic", "Taml", True, False, "taml", 0.08, tag="ta"),
    Lang("te", "te", "telu", "indic", "Telu", True, False, "telu", 0.1, tag="te"),
    Lang("gu", "gu", "gujr", "indic", "Gujr", True, False, "gujr", 0.2, tag="gu"),
    Lang("pa", "pa", "guru", "indic", "Guru", True, False, "guru", 0.2, tag="pa"),
    Lang("kn", "kn", "knda", "indic", "Knda", True, False, "knda", 0.1, tag="kn"),
    Lang("ml", "ml", "mlym", "indic", "Mlym", True, False, "mlym", 0.1, tag="ml"),
    Lang("or", "or", "orya", "indic", "Orya", True, False, "orya", 0.3, tag="or"),
]}

# Latin tokens documents mix into other scripts: acronyms, units, brand-like words, codes.
LATIN_WORDS = (
    "PDF USD EUR ID No. OK URL HTTP www email Wi-Fi iPhone Android Windows Office Excel Word Google Microsoft Apple Samsung Sony Toyota "
    "Nike IBM NASA UN WHO EU USA UK AI IT CEO PhD MBA GDP CPU GPU USB SMS ATM VAT km kg cm mm GB MB Hz kW m2 A4 B5 ISO CO2 DNA RNA "
    "Facebook Twitter YouTube Wikipedia Tokyo Seoul Paris London Berlin Dubai Cairo Delhi Moscow Boston Texas Mr. Dr. Inc. Ltd. Co. "
    "Bank Invoice Total Date Page Tel Fax Item Qty Price Amount Balance Account"
).split()


def corpus_dir() -> Path:
    return Path(os.environ.get("ONEOCR_TEXT_ROOT", "texts-cache")) / "ms"


def format_text(s: str) -> str:
    """The rendering form: NFC, Hebrew points dropped; format characters stay (the shaper needs them)."""
    s = unicodedata.normalize("NFC", s)
    return HEBREW_POINTS.sub("", s)


def label_of(drawn: str) -> str:
    """The truth label: the drawn text without its zero-width and bidi format characters."""
    return "".join(c for c in drawn if c not in FORMAT_CHARS)


def is_calib_article(corpus: str, page: int) -> bool:
    """One article in ten of the training split is set aside for calibration (its own text split: the recognizer never trains on it and it is
    not a dev or sealed article either)."""
    return int(hashlib.sha256(f"calib:{corpus}:{page}".encode()).hexdigest()[:8], 16) % 10 == 0


class Corpus:
    """Paragraphs of one language and split (train, calib, dev, sealed), loaded once."""

    def __init__(self, lang: Lang, split: str):
        self.lang = lang
        self.paras: list[str] = []
        path = corpus_dir() / f"{lang.corpus}.jsonl"
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                s = r["split"]
                if s == "train":
                    s = "calib" if is_calib_article(lang.corpus, r["page"]) else "train"
                if s == split:
                    self.paras.append(format_text(r["text"]))
        if not self.paras:
            raise RuntimeError(f"no {split} paragraphs for {lang.code} in {path}")
        charset = charset_ms.load(HERE / "data" / f"charset-{lang.family}-v1.txt")
        self.charset = set(charset[1:])
        self.classes = [c for c in charset[1:] if unicodedata.category(c)[0] in "LM" and not c.isascii()]
        self.symbols = [c for c in charset[1:] if unicodedata.category(c)[0] in "PS"]


def window(rng: random.Random, para: str, lang: Lang) -> str:
    """A run of the paragraph: a few words for spaced scripts, a stretch of characters (cut after punctuation if possible) otherwise."""
    if lang.spaced:
        words = para.split(" ")
        n = min(len(words), max(1, int(rng.lognormvariate(1.9, 0.6))))
        s = rng.randrange(0, max(1, len(words) - n + 1))
        return " ".join(words[s:s + n])
    n = min(len(para), max(2, int(rng.lognormvariate(2.9, 0.6))))
    s = rng.randrange(0, max(1, len(para) - n + 1))
    t = para[s:s + n]
    return t.strip()


def to_digits(s: str, style: str | None, p: float, rng: random.Random) -> str:
    if style and rng.random() < p:
        m = DIGITS[style]
        return s.translate({ord(a): b for a, b in zip(ASCII_DIGITS, m, strict=True)})
    return s


def number_text(rng: random.Random, lang: Lang) -> str:
    kind = rng.choice(["date", "amount", "phone", "id", "pct", "time", "range", "plain"])
    d = lambda lo, hi: rng.randint(lo, hi)  # noqa: E731
    if kind == "date":
        t = rng.choice([f"{d(1, 28)}/{d(1, 12)}/{d(1990, 2030)}", f"{d(1990, 2030)}-{d(1, 12):02d}-{d(1, 28):02d}", f"{d(1, 28)}.{d(1, 12)}.{d(1990, 2030)}"])
    elif kind == "amount":
        t = f"{d(1, 99999):,}" + (f".{d(0, 99):02d}" if rng.random() < 0.6 else "")
        t = rng.choice([t, "$" + t, t + " USD", "€" + t, "₹" + t, "¥" + t])
        if lang.family == "arab":
            t = t.replace(",", "٬") if rng.random() < 0.3 else t
    elif kind == "phone":
        t = rng.choice([f"+{d(1, 99)} {d(100, 999)} {d(1000, 9999)}", f"({d(100, 999)}) {d(100, 999)}-{d(1000, 9999)}", f"{d(10, 99)}-{d(1000, 9999)}-{d(1000, 9999)}"])
    elif kind == "id":
        t = rng.choice(["No. ", "ID ", "#", "", "A-", "REF "]) + str(d(1, 10**d(3, 9)))
    elif kind == "pct":
        t = f"{d(0, 100)}%" if rng.random() < 0.7 else f"{d(0, 99)}.{d(0, 9)}%"
    elif kind == "time":
        t = f"{d(0, 23):02d}:{d(0, 59):02d}"
    elif kind == "range":
        t = f"{d(1, 40)}-{d(41, 90)}"
    else:
        t = str(d(0, 10**d(1, 8)))
    return to_digits(t, lang.digit_style, max(lang.digit_p, 0.0) * 1.0, rng)


def mixed_text(rng: random.Random, para: str, lang: Lang) -> str:
    """Prose with 1-3 Latin tokens or figures inserted at word or character boundaries."""
    t = window(rng, para, lang)
    parts = t.split(" ") if lang.spaced else list(t)
    for _ in range(rng.randint(1, 3)):
        tok = rng.choice(LATIN_WORDS) if rng.random() < 0.6 else number_text(rng, Lang(**{**lang.__dict__, "digit_style": None}))
        parts.insert(rng.randrange(0, len(parts) + 1), tok)
    return (" " if lang.spaced else "").join(parts) if lang.spaced else _join_cjk(parts)


def _join_cjk(parts: list[str]) -> str:
    out = ""
    for p in parts:
        if out and p.isascii() and out[-1].isascii() and len(p) > 1:
            out += " "
        out += p
    return out


def uniform_text(rng: random.Random, corpus: Corpus) -> str:
    n = rng.randint(2, 10)
    cls = corpus.classes
    s = "".join(rng.choice(cls) for _ in range(n))
    if corpus.lang.spaced and n > 4 and rng.random() < 0.5:
        k = rng.randint(1, n - 1)
        s = s[:k] + " " + s[k:]
    return s


def symbols_text(rng: random.Random, corpus: Corpus) -> str:
    """Punctuation, currency, arrows and brackets among digits and Latin letters, so the symbol classes the wiki text lacks are seen."""
    pool = corpus.symbols
    parts = []
    for _ in range(rng.randint(2, 7)):
        r = rng.random()
        parts.append(rng.choice(pool) if r < 0.55 else str(rng.randint(0, 999)) if r < 0.8 else rng.choice(LATIN_WORDS))
    if rng.random() < 0.4:
        o, c = rng.choice(["()", "[]", "{}", "<>", "\u300c\u300d" if corpus.lang.family == "cjk" else "\u00ab\u00bb"])
        parts.insert(0, o)
        parts.append(c)
    return ("" if rng.random() < 0.4 else " ").join(parts)


# --- syllable-focused text for the Brahmic scripts the recognizer misreads most (vowel signs, conjunct stacks, anusvara and visarga) ------------
# Code point layout of each script: (consonants, vowel signs, virama, anusvara / visarga / candrabindu). Used both to score how hard a corpus
# word is and to build random syllables from the script's own rules (consonant [virama consonant]* [vowel sign] [anusvara|visarga]).
BRAHMIC = {
    "te": (range(0x0C15, 0x0C3A), [*range(0x0C3E, 0x0C45), *range(0x0C46, 0x0C49), *range(0x0C4A, 0x0C4C)], 0x0C4D, [0x0C02, 0x0C03, 0x0C01]),
    "kn": (range(0x0C95, 0x0CB4), [*range(0x0CBE, 0x0CC5), *range(0x0CC6, 0x0CC9), *range(0x0CCA, 0x0CCC)], 0x0CCD, [0x0C82, 0x0C83]),
    "gu": (range(0x0A95, 0x0AB4), [*range(0x0ABE, 0x0AC6), *range(0x0AC7, 0x0ACA), *range(0x0ACB, 0x0ACD)], 0x0ACD, [0x0A82, 0x0A83, 0x0A81]),
}


# Consonants a Telugu, Kannada or Gujarati recognizer swaps for one another in the small second form a conjunct draws under or after the first
# (aspirated for plain stops, dentals for look-alike letters). They were read off the page-level error pairs of the pre-fine-tune recognizer on
# dev pages; lines that put them in the second position of a conjunct are drawn more often.
CONFUSABLE = {
    "te": "ధథదతభబఫపఛచనసగలణయశవ",
    "kn": "ನಸಧದಥಲಟಯಕವತರ",
    "gu": "ધદઘચરજળ",
}


def hardness(word: str, lang_code: str, confusable: bool = False) -> float:
    """How many of the marks that get dropped or garbled a word carries: conjunct links count 2, vowel signs 1, anusvara-like signs 1.5."""
    spec = BRAHMIC.get(lang_code)
    if not spec:
        return 0.0
    _, signs, virama, nasal = spec
    sg, ns = {chr(c) for c in signs}, {chr(c) for c in nasal}
    conf = CONFUSABLE.get(lang_code, "") if confusable else ""
    score = sum(2.0 if c == chr(virama) else 1.0 if c in sg else 1.5 if c in ns else 0.0 for c in word)
    return score + sum(3.0 for a, b in zip(word, word[1:]) if a == chr(virama) and b in conf)  # a confusable second form: the hard case


def word_table(corpus: "Corpus", confusable: bool = False) -> tuple[list[str], list[float]]:
    """Distinct words of the corpus split with the cumulative hardness weights (built once per corpus)."""
    attr = "_words_conf" if confusable else "_words"
    t = getattr(corpus, attr, None)
    if t is None:
        seen = sorted({w for p in corpus.paras for w in p.split(" ") if 1 < len(w) <= 24 and all(c in corpus.charset for c in w)})
        words = [w for w in seen if hardness(w, corpus.lang.code, confusable) > 0]
        cum, acc = [], 0.0
        for w in words:
            acc += hardness(w, corpus.lang.code, confusable) ** 1.5  # heavier words are drawn more often, but not only the heaviest
            cum.append(acc)
        t = (words, cum)
        setattr(corpus, attr, t)
    return t


def hard_words_text(rng: random.Random, corpus: Corpus, confusable: bool = False) -> str:
    import bisect

    words, cum = word_table(corpus, confusable)
    if not words:
        return window(rng, rng.choice(corpus.paras), corpus.lang)
    n = rng.randint(1, 4)
    return " ".join(words[min(bisect.bisect(cum, rng.random() * cum[-1]), len(words) - 1)] for _ in range(n))


def syllable_text(rng: random.Random, corpus: Corpus, bias: float = 0.0) -> str:
    """Random orthographic syllables built from the script's own rules: the stacks and sign combinations that prose rarely shows often enough."""
    cons, signs, virama, nasal = BRAHMIC[corpus.lang.code]
    cons = [chr(c) for c in cons if chr(c) in corpus.charset]
    signs = [chr(c) for c in signs if chr(c) in corpus.charset]
    nasal = [chr(c) for c in nasal if chr(c) in corpus.charset]
    v = chr(virama)
    conf = [c for c in CONFUSABLE.get(corpus.lang.code, "") if c in corpus.charset]

    def syllable() -> str:
        s = rng.choice(cons)
        for _ in range(rng.choices([0, 1, 2], [0.45, 0.45, 0.10])[0] if not bias else rng.choices([1, 2], [0.85, 0.15])[0]):  # conjunct links
            s += v + (rng.choice(conf) if bias and conf and rng.random() < bias else rng.choice(cons))
        if rng.random() < 0.8:
            s += rng.choice(signs)
        if rng.random() < 0.3:
            s += rng.choice(nasal)
        return s

    return " ".join("".join(syllable() for _ in range(rng.randint(1, 4))) for _ in range(rng.randint(1, 4)))


def sample_line(rng: random.Random, corpus: Corpus, mix: dict[str, float]) -> tuple[str, str]:
    """(drawn text, source kind)."""
    lang = corpus.lang
    kinds, weights = zip(*mix.items(), strict=True)
    kind = rng.choices(kinds, weights)[0]
    para = rng.choice(corpus.paras)
    if kind == "book":
        t = window(rng, para, lang)
        t = to_digits(t, lang.digit_style, lang.digit_p, rng) if rng.random() < 0.5 else t
    elif kind == "numbers":
        t = number_text(rng, lang)
    elif kind == "mixed":
        t = mixed_text(rng, para, lang)
    elif kind == "uniform":
        t = uniform_text(rng, corpus)
    elif kind == "symbols":
        t = symbols_text(rng, corpus)
    elif kind == "hardwords":
        t = hard_words_text(rng, corpus)
    elif kind == "confwords":
        t = hard_words_text(rng, corpus, confusable=True)
    elif kind == "syllables":
        t = syllable_text(rng, corpus)
    elif kind == "conjuncts":
        t = syllable_text(rng, corpus, bias=0.8)
    elif kind == "short":
        t = " ".join(para.split(" ")[: rng.randint(1, 2)]) if lang.spaced else para[: rng.randint(1, 4)]
    else:
        raise ValueError(kind)
    t = t.strip()
    if kind in ("book", "mixed") and not any(unicodedata.category(c)[0] in "LN" for c in t):
        return sample_line(rng, corpus, mix)  # punctuation only: draw again
    return t, kind
