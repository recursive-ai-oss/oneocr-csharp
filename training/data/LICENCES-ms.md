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
- PaddleOCR 3.7.0 (paddlepaddle 3.3.1, paddlex 3.7.2) in a virtual environment of its own, with the stock recognizers the package downloads for the documented `lang` codes (`ch`, `chinese_cht`, `japan`, `korean`, `ar`, `fa`, `ur`, `hi`, `ta`, `te`, and `kn` where the package accepts it) and its default PP-OCRv6 pipeline on the Chinese and Japanese rows. Run as a command-line style black box over page images; nothing of it is read, imported into `training/`, or used as a label. `bench/competitors/run_ms.sh` is the runner.
- Apple Vision through its public `VNRecognizeTextRequest` API (`bench/vision/main.swift`), one recognition language per set among those the installed system lists. Black box, evaluation only.

## Real public pages for evaluation

Rows `ms-<lang>-pdf` (translated federal publications, text layer as truth where two readers agree) and `ms-<lang>-web` (language-edition Wikipedia articles of the held-out article splits, DOM text as truth). Pages are rendered and used for local evaluation only; neither the PDFs nor the pages are redistributed. A page that carries a (c) mark, a permission or an all-rights-reserved notice, or any embedded image is dropped (`bench/oneocr_bench/realpdf.py`), which also removes the licensed photographs of the USCIS guides.

| source | verdict | clause | URL | date |
|---|---|---|---|---|
| US federal works, baseline | usable | 17 U.S.C. 105(a): "Copyright protection under this title is not available for any work of the United States Government" | https://www.copyright.gov/title17/92chap1.html | 2026-12-02 |
| USCIS translated guides and brochures (`M-618` Welcome to the United States, `M-1186` refugee and asylee brochure) | usable for the text; photographs excluded | Website policies: "Information presented on this WWW site is considered public information and may be distributed or copied." and "Some of the images on USCIS.gov have been licensed for use by USCIS on a non-exclusive and non-transferable basis ... They are not in the public domain and should not be used except as they appear as part of this website." The guide's own notice: "The information presented in Welcome to the United States: A Guide for New Immigrants is considered public information and may be distributed or copied without alteration unless otherwise specified." Our cut drops every page with an embedded image, and uses the pages for measurement only (no redistribution, so "without alteration" is not engaged). | https://www.uscis.gov/website-policies ; https://www.uscis.gov/sites/default/files/document/guides/M-618.pdf | 2026-12-03 |
| IRS publications (`Publication 1`, Your Rights as a Taxpayer, in Arabic and Korean) | usable | Internal Revenue Manual 1.17.8: "Government publications that are prepared by Government Officers or employees as part of their official duties are not subject to copyright protection." | https://www.irs.gov/irm/part1/irm_01-017-008 | 2026-12-03 |
| SSA multilanguage publications | usable, not used yet (the host refuses our honest User-Agent; see below) | "The information, statistics, and documents posted on our website have been prepared by staff of the Social Security Administration in the course of their official work as federal employees. Therefore, the work is in the public domain and is not protected by copyright." | https://www.ssa.gov/policy/accessibility.html | 2026-12-03 |
| Wikipedia article text (Arabic, Persian, Urdu, Hebrew, Hindi, Bengali, Tamil, Telugu, Gujarati, Punjabi, Kannada, Malayalam, Odia, Japanese, Korean, Chinese editions) | usable under CC BY-SA 4.0, attribution | "all original textual content is licensed under the GNU Free Documentation License (GFDL) and the Creative Commons Attribution-Share-Alike 4.0 License. Some text may be available only under the Creative Commons license"; the page also warns that "some text and images may be included when it is believed that this inclusion is permitted by fair use" and that dumps "may contain some copyright infringements which have not yet been noticed and removed", which we accept for local evaluation use. Pages are loaded at a pinned revision; images are hidden and never used. | https://dumps.wikimedia.org/legal.html | 2026-12-03 |

Notes:

- Only sites that answer an honest User-Agent (`oneocr-bench-fetch/1.0`) with a request rate of about one per second are fetched. `www.ssa.gov` answered 403, so no SSA document is in the rows although the licence is clear. Publishers whose pages we could not reach or whose notice we did not read (HUD, CFPB translated guides, FEMA, CDC, EEOC) are not used; the HUD announcement that translated materials are being removed also makes their URLs unstable.
- Source documents are pinned by SHA-256 in the private lists the cuts record; dev and sealed rows use different documents and different article sets (articles by the hash split of `data/wiki.py`).
