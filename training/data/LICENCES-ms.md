# Terms verdicts for the multi-script data (CJK, Arabic script, Hebrew, Indic)

Checked 2026-12-02/03 from each source's own licence text. Quotes are verbatim. "Usable" means usable for training and evaluation of the
shipped models and for publishing numbers; no source below is redistributed as data.

## Fonts: 165 families, all SIL OFL 1.1 — usable

- Source: github.com/google/fonts pinned at commit e7db6ca603fd4862010383ff17ffd6cc4ffac1c0. Every family's own `OFL.txt` was read and its SHA-256 recorded in `fonts_ms.yaml` next to the font file's own SHA-256 (272 files; the list and splits are built by `data/fonts.py` from `font_families_ms.yaml`).
- Clause: "Permission is hereby granted, free of charge, to any person obtaining a copy of the Font Software, to use, study, copy, merge, embed, modify, redistribute, and sell modified and unmodified copies of the Font Software, subject to the following conditions".
- Fonts are only used to render text on the training machine, unmodified, and are not redistributed. Some families carry Reserved Font Names (Noto Sans/Serif CJK: "Source"; the Nanum families); since the files are used unmodified the reservation does not apply.
- Three splits per script group (train, dev, sealed); the evaluation cuts use fonts the training sets never draw, except where a group has too few families (listed in each cut's manifest as `font_split`).

## Wikipedia text for line and page corpora — usable under CC BY-SA 4.0 (attribution)

- Source: https://dumps.wikimedia.org/legal.html, read 2026-12-02: "all original textual content is licensed under the GNU Free Documentation License (GFDL) and the Creative Commons Attribution-Share-Alike 4.0 License". Dump date 20261101; the byte ranges and their SHA-256 are pinned in `texts_ms.yaml`.
- CC BY-SA applies to the text and to adaptations of it that are distributed. Our shipped weights are not an adaptation of any article; evaluation pages that contain article sentences are not redistributed as data. Wikipedia and its contributors are credited in THIRD-PARTY-NOTICES.
- Articles are split by a hash of language and page id: train / calibration / dev / sealed, so no sentence appears in two splits.
- Chinese is converted between scripts with OpenCC tables (`opencc-python-reimplemented` 0.1.7, Apache-2.0 on its PyPI page).

## Competitor models run as black boxes (evaluation only)

- Tesseract 5.3.4 with the stock `tessdata_best` 4.1.0 models, called as a command-line program on page images. The model files are not read by our code, not redistributed and never used for training or labels. Files are pinned by SHA-256 in `bench/ms-tessdata.sha256`.

## Real public pages for evaluation

See the table at the end of this file (filled in as sources are cleared).

| source | verdict | clause | URL | date |
|---|---|---|---|---|
