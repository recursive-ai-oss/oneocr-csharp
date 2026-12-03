# Multi-script data (CJK, Arabic script, Hebrew, Indic)

Everything here is generated from open fonts and CC BY-SA Wikipedia text, with truth that is the string the generator drew. No label comes
from an OCR engine. Sources and verdicts: `LICENCES-ms.md`. Fonts: `font_families_ms.yaml` -> `fonts_ms.yaml` (165 OFL families, 272 files,
pinned). Text: `texts_ms.yaml` (dump 20261101, pinned byte ranges), `python -m data.wiki fetch|extract`.

## Charsets (drafts until a model ships against them)

One class per code point; class 0 is the CTC blank, class 1 the space. Rebuilt by `python -m data.charset_ms build`.

| family | file | classes (with blank) | covers |
|---|---|---|---|
| CJK | `charset-cjk-v1.txt` | 12,419 | 9,327 ideographs, 2,412 Hangul syllables and jamo, kana 255, CJK/full-width punctuation, ASCII and common signs |
| Arabic script | `charset-arab-v1.txt` | 237 | Arabic, Persian, Urdu letters, harakat, both digit sets, punctuation |
| Hebrew | `charset-hebr-v1.txt` | 169 | letters with final forms, maqaf, geresh, gershayim (no points) |
| Indic | `charset-indic-v1.txt` | 961 | nine scripts; one-script files `charset-<iso15924>-v1.txt` (207-253 classes) |

The ideograph set is the union of GB 2312 level 1 (3,755), the Big5 frequently-used level (5,401), JIS X 0208 level 1 (2,965) (7,174
together) and the ideographs that make up 99.99% of the ideograph occurrences of each of the four CJK corpora
(`cjk_corpus_classes.txt`). The uncut union of all three standards is 16,281 ideographs (19,354 classes); that file is not kept.
Share of corpus characters outside the CJK charset (mostly Latin-extended, Cyrillic and Greek, which the Latin recognizer reads):
zh-Hans 0.073%, zh-Hant 0.072%, ja 0.022%, ko 0.038% (`ms_stats.json`). Zero-width joiners, bidi marks and Hebrew points are not classes.

## Line sets (`configs/lines-ms-v1.yaml`, packs under `$ONEOCR_DATA/lines-ms-v1/`)

Clean packs in the Latin pipeline's format (height 48, `clean.u8` + `labels.jsonl` + `RUN.json`); degradation is applied later by the
existing GPU stage. 1,784,975 lines in 125 packs (27 GB); `lines-ms-v1.manifest.json` has the hash of every pack.

| set suffix | what | fonts / articles |
|---|---|---|
| `_train` | prose 55%, numbers 12%, prose with Latin runs 15%, uniform class draws 12%, short 6% | train fonts / train articles |
| `_rare` | uniform class draws 70%, symbols 25%, short 5%: brings rare ideographs and signs into training | train / train |
| `_calib` | same mix, 3,000 lines per language, for confidence calibration | dev fonts / calibration articles (one article in ten of the training split) |
| `_dev` | same mix, 2,000 lines, model selection | dev fonts / dev articles |

Lines per language (train + rare): zh-Hans, zh-Hant, ja 180k each, ko 150k, ar, fa, ur 95k each, he 95k, each Indic language 70k. 15-20% of
ja and zh-Hant lines are vertical columns. Class coverage over train+rare (occurrences): CJK 12,418 classes, 54 never seen (rare
extension-B ideographs and symbols no training font has), 71 under 10, 2,247 under 50, 9,246 under 200; Arabic 236 / 1 unseen; Hebrew 168 / 6;
Indic 960 / 49 (script letters with no glyph in a training font). The long tail of CJK classes is the thing to watch in training.

Crop convention (same as the Latin lines): ink box cut H/4 above and below and H/2 left and right with jitter, scaled to height 48. Vertical
columns are drawn top to bottom with the font's vertical alternates and rotated 90 degrees counter-clockwise; labels are in reading order.
Right-to-left lines are rendered as the bidirectional algorithm lays them out (visual order in the picture) with the label in logical order,
so a recognizer outputs visual order and the page stage applies UAX #9.

Known imperfections: Wikipedia paragraphs keep some HTML entities (`&ndash;`) that were drawn as text; `bpmfiansui` (draws zhuyin beside
each character) was dropped from the generators after a contact sheet showed it; Hanzi fonts for Simplified Chinese are 4 train + 1 dev
family, so dev fonts are few; Odia, Malayalam and Simplified Chinese have no sealed font of their own (the dev font is reused and the
set manifest says so).

## Page sets

`bench/oneocr_bench/ms_sets.py` cuts `ms-dev-v1` (53 sets: per language clean, scan and mixed, plus ja and zh-Hant vertical; 30 pages each;
1,590 pages, 4,829 files) from Chromium-rendered pages with word and line boxes from the browser's own geometry in logical order; scan
pages go through the 1.0 scan degradation with boxes moved with the pixels. Hashes: `bench/manifests/ms-dev-v1/`. Scorer: `ms_score.py`
(CER for every script, WER for spaced scripts only, order, ECE); baselines: `bench/ms-dev-v1-baselines.md`.
