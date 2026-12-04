# Indic recognizer 0.1.1 — data and recipe

Labels: exact truth from the renderers only (Pillow + Raqm lines, Chromium-laid-out web lines whose labels are the DOM line text). No model or
third-party output is used as a label. Texts: Wikipedia articles of the training split (CC BY-SA, see LICENCES-ms.md); fonts: the pinned
training-split OFL families (fonts_ms.yaml). Dev crops, calibration crops and dev pages use other fonts and articles.

Line sets (seeded, `configs/lines-ms-u170.yaml`, `configs/lines-ms-u170-web.yaml`):
- `{te,kn,gu}_focus` 80k lines each: prose, words weighted by conjunct links / vowel signs / anusvara-visarga, random orthographic syllables.
- `{te,kn,gu}_focus2` 60k each: adds words and syllables whose second consonant of a conjunct is one the first stage swapped
  (`gen/ms_text.py CONFUSABLE`, read off dev page errors of the starting recognizer).
- `{hi,bn,ta,te,gu,pa,kn,ml,or}_replay` (25k, 15k for te/kn/gu) and `_rarereplay` (4k): the original line mix, to hold the other scripts.
- `{te,kn,gu}_web` (about 10-14k each): `gen/ms_web_lines.py`, Chromium at device-pixel ratios 1-3.125, viewports 794-1280 px, body 11-20 px.

Recipe: stage 1 (`fam-indic-ft.yaml`, 12k steps from the shipped checkpoint), stage 2 (`fam-indic-ft2.yaml`, 8k steps), then the stage-2
weights are interpolated with the shipped weights, w = 0.6 * shipped + 0.4 * stage 2 (`export.blend_checkpoints`, Wortsman et al. 2022),
because the stage-2 weights alone lost accuracy on Oriya and Punjabi. A third run with the replay weighted 3x (`fam-indic-ft3.yaml`) did not
keep them better and was dropped. Calibration: `eval.ms_calibrate` on calibration crops (calibration articles, dev fonts), as for the shipped model.
Selection is on page-level reads of the dev sets (`bench/scripts/ms_indic_dev.sh`); line-level dev CER did not predict page results.
