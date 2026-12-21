# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

Display reading, from the issue reporter's second set of photos. Readings of documents and of every other picture are unchanged, down to the byte. The API is unchanged.

### Fixed

- **Deliberate photos of a device are read at any resolution.** A phone photo of a meter on a plain table is 12 megapixels, the display is 3 to 5 % of it, and the window finder, which looks at the picture at 512 pixels, found nothing. A picture whose long side is three times that or more is now also searched in nine overlapping tiles when the whole-picture look finds no window, and a small window on a plain surround counts as the subject of the photo (a photographer who fills the frame with a device on a bare table meant to read it). The size limits scale with the picture, not with a pixel count. Of the reporter's new photos, the infrared thermometer now reads `28.9` (both lines) and `83.8`; the other five devices in that set are still not read correctly.
- **The last digit of a clock is no longer lost on a pale display.** `00:00:58` was read `00:00:5`: the box of the readout was cut to a thin sliver of ink, so the allowance for the following digit was a few pixels. The line is now followed from its whole detected box.
- **More of the printed words on a display come back.** A legend beside the glass, or printed between the digits inside a loose readout box, is returned (`RH:`, `Date:`, `Temp:`, `GLU`, `mmol/L`), and a word the display recognizer garbled (`I ime`) is replaced by the ordinary reading of the same ink. The ordinary reading they come from now goes through the angle search first, so `Time:` on a slightly tilted photo is no longer garbled.

### Measured

On the 1,019 real display photos, each read by models that never saw it: readouts found, characters read wrong and readouts exactly right on the 60 evaluation photos in which the readouts cover at least 5 % of the picture are unchanged from 1.6.5 (found 63.2 %, 87.3 % of the text lines exactly right, 3.6 % of their characters wrong); over all 772 such photos found stays 63.6 %. The 247 photos in which the readouts cover less than 5 % of the picture still mostly read as ordinary text; 18 more of them, all deliberate photos of a meter, now read as displays.

## [1.6.5] - 2026-12-18

Display reading, from the issue reporter's retest, and a faster display reading. Readings of documents and of every other picture are unchanged, down to the byte. The API is unchanged.

### Fixed

- **Upside-down digits no longer win the turn of the picture.** A display photographed upside down (the SpO2 meter) was read as letters, such as `5L` and `L6` for `75` and `97`, because letters that scored well beat the right way up. A word that mixes digits and letters now counts for nothing when the turns of a display photo are compared, so the digits decide.
- **The last digit of a readout is no longer cut off as often.** A seven-segment `1` sits at the right edge of its cell, with a wide gap before it, and the box of a readout often ended in front of it (`1501` read as `150`, `15:01` as `15:0`, `00001` as `0000`). The box of a display line now follows the ink across a gap of up to 0.8 line heights (other lines: 0.25) and up to 0.8 line heights beyond the end of the box, never into a neighbouring line. The cost: a wide gap can now join a readout to a mark beside it. On the reporter's photos the date `12.12` of the humidity meter reads as `1212` and `05.16` of the USB meter as `05.1`.

### Changed

- **The printed words on a display are returned.** Units and labels on the glass (`VDD`, `Cur`, `mAh`, `Time`, `KETONE`, `mmol/L`, `GLU`) were thrown away with the rest of the page whenever a display was read. They are now returned as lines of their own, after the readouts: words of three letters or more, read with high confidence, that lie inside a display window and not over a readout. On the reporter's eight pictures 10 of the 23 printed words are returned exactly, none of them on 1.6.4.
- **A photo whose display is plainly its subject is settled sooner.** When the first reading of a picture with few words is weak, the display stages now read it once at its prepared angle, and when that reading holds confidently read digits in a window that is a large share of the picture, it is the page and the search over other angles is skipped. Any other picture goes on as before.
- **Display photos read faster.** The page detector's findings are kept for the whole call and shared by the ordinary and the display reading, the side-by-side reads of a display photo are gone, and crop reads are grouped in pairs. The text, boxes and confidences of every document and every picture that is not a display are byte for byte those of 1.6.4, at every degree of parallelism and on every instruction set.

### Measured

Quality numbers are on the 111 real display photos, read by models that never saw them. The 60 photos in which the readouts cover at least 5 % of the picture: readouts read exactly right 66.7 % (1.6.4: 62.1 %), characters read wrong 22.8 % (23.2 %), readouts found 63.2 % (63.2 %). Over all 772 such photos of the whole set, readouts found 63.6 % (63.3 %). Of the 20 values on the reporter's photos, 13 are read (11 on 1.6.4). The stray lines per photo rise by the printed words that are now returned.

Time, on a 16-core desktop processor with nothing else running, the published tool compiled ahead of time: 20 display photos 2.09 s each on one core (1.6.4) and 1.66 s now; 0.85 s and 0.66 s with four threads. The reporter's eight pictures 3.89 s and 2.88 s on one core, 1.77 s and 1.25 s with four threads. Restricted to AVX2 instructions, a stand-in for an older desktop: 3.05 s and 2.38 s for the 20 display photos on one core. Pages of text, measured on 30 to 100 pages of each of six kinds of document, take the same time (within 3 %) and read byte for byte the same. Peak memory with four threads on the reporter's pictures is 291 MB.

## [1.6.4] - 2026-12-18

A patch for scanned forms and other documents that read worse on 1.6.0 to 1.6.3 than on 1.5.1. The API is unchanged.

### Fixed

- **Scanned forms with many tick boxes, stamps and specks lost printed labels.** Since 1.6.0, every reading removed the one-character marks of a page that held a dozen or more of them, and with them every line of four or more letters and no digits that sat in an ordinary text block: labels such as a title, a field name or a box caption. The clean-up is meant for photos of device displays, whose grain reads as stray marks. It now applies only to a reading that is made with the display stages and stands as a display reading. Every other reading, and every reading with `OcrOptions.RefineDisplays = false`, goes through the same code path as 1.5.1, so a form, a certificate or a letter reads as it did there. The search for the page angle, which compares several readings of a page, no longer sees the clean-up either.
- The decision between "a document" and "a photo of a display" is made as in 1.6.3, so which pictures are read as displays does not change.
- Tested on synthetic scanned forms (150 to 300 dpi, skewed up to 6 degrees, faint and sparse print, hundreds of ticks, glyph marks and specks, stamps and signatures), on crops of their fields and on the report's consumer pages, 1,836 pictures in all: the text, boxes and confidences are byte for byte those of 1.5.1. On 848 pages of the development sets they are byte for byte those of 1.6.3.

### Changed

- **Small photos of devices that are read as ordinary text keep their stray marks.** A low-resolution photo of a device (a few hundred pixels wide) whose display is not read, because the picture reads as a document or the display is not its subject, no longer has its stray one-character marks removed. On the pool of about 1,000 real display photos, 20 of 592 photos read in this check change, all of this kind. Which readouts are found and how many are read exactly right does not change; the number of stray lines per photo rises from 2.1 to 3.7 on average over the photos whose display is the subject. Photos whose display is read keep the clean-up as in 1.6.3, and so do the 60 photos on the evaluation set: 62.1 % of readouts exactly right, 23.2 % of characters wrong and 63.2 % of readouts found, as in 1.6.3.

## [1.6.3] - 2026-12-17

A patch for the display reading of 1.6.0 to 1.6.2: small pictures that hold a line or a form field, such as a name or a number cut out of a scanned form, are read as ordinary text again. The API is unchanged.

### Fixed

- **Crops of form fields were read as if they were photos of a device display.** A strip with a label and a typed or handwritten entry (a few hundred pixels wide, 50 to 100 high) looked to the display stages like a window with a readout in it, and the display recognizer read the entry with high confidence. The reading was then often turned a quarter or half turn and came back as wrong text. On 698 synthetic form-field crops, 1.6.2 turned 176 of them (146 with `DetectOrientation = false`) and read 46.3 % of the words right (41.3 % with orientation detection off); 1.5.1 turned 37 (0) and read 48.8 % (43.8 %); 1.6.3 reads exactly as 1.5.1 on every one of the 698 crops, with orientation detection on or off.
- **A picture smaller than about 256 by 256 pixels is read as ordinary text.** The size is counted at 200 dpi: a picture that declares another resolution is scaled to it (65,536 pixels at 200 dpi). A tight photo of a device display under that size, a thermometer or blood-pressure readout cut close, is read as text too and no longer as a display. On the pool of about 1,000 real display photos this changes the 21 photos of one source whose crops are that small: the share of readouts found there falls from 52.4 % to 23.8 %. Over all 772 photos where the display is the subject the share found goes from 64.1 % to 63.3 %.
- **`OcrOptions.DetectOrientation = false` never turns a picture.** The quarter-turn search of the display reading ignored it; it now runs only when orientation detection is on.
- **The clean-up of stray marks leaves small pictures alone.** Since 1.6.0 a picture with a dozen or more one-character lines (a scribble) lost them in its ordinary reading. That still applies to photos, as in 1.6.2, but not to the small pictures above, which keep every mark as in 1.5.1.

On the 111 real display photos (166 readouts), every photo read by models that never saw it, the 60 photos in which the readouts cover at least 5 % of the picture give: readouts read exactly right 62.1 %, characters read wrong 23.2 %, readouts whose box is found 63.2 %, the same as 1.6.2. Of the 20 values on the issue reporter's photos, 11 are read, as in 1.6.2. Document output is identical to 1.6.2 on the development sets (Latin, real-PDF, financial, multi-script), on the sealed and held-out sets and on the receipt photos.

## [1.6.2] - 2026-12-17

A patch to device-display reading (1.6.0, 1.6.1): a display is read only when it is the subject of the photo. Pages that read as documents are read as before; the API is unchanged.

### Changed

- **A photo that merely has a display in it is read as ordinary text.** In 1.6.0 and 1.6.1 any photo in which the display stages found a number in a display window came back as display lines: a clock on a wall in a room, a meter in a street scene, a watch on a wrist in a larger picture. The display reading now stands only when the window that holds the number covers at least a tenth of the picture; on any other photo the ordinary reading of the picture is the result, exactly as it reads without the display models (and as 1.5.1 read it). The share (a tenth) was chosen by taking each photo source out in turn and sorting its photos into those whose readouts cover at least 5 % of the picture (judged from the true readout boxes, before any reading) and the rest; it is a constant, not an option.
- **Measured on real photos, every photo read by models that never saw it.** The 111-photo set (166 readouts) holds 60 photos whose readouts cover at least 5 % of the picture. On those 60, the engine reads **62.1 %** of the readouts exactly right (1.6.1: 63.2 %), reads **23.2 %** of the characters wrong (23.7 %) and finds the box of **63.2 %** of the readouts (64.4 %; a found box overlaps the true one by at least half). The best other engine on the same 60 photos, run as a black box with stock models: 47.1 % exactly right (PaddleOCR PP-OCRv5 server), 40.1 % of characters wrong (the same engine) and 62.4 % found (Apple Vision, accurate). The other 51 photos hold displays that cover a small part of the picture; there the engine now reads 27 % of the readouts exactly right (1.6.1: 57 %), because on most of them it no longer reads the display at all, which is the point of the change. Over the pool of about 1,000 real display photos, 772 have readouts covering at least 5 % of the picture; on those the box of 64.1 % of the readouts is found (1.6.1: 64.8 %) with 2.4 extra lines per photo (2.3).
- **What still reads as a display.** Of the 247 pool photos whose readouts cover under 5 % of the picture, 46 still take the display path, because the display window (the device) fills a tenth of the picture or more: close-ups of a pulse oximeter or a multimeter are typical. On the rest, 201 photos, the output is the ordinary reading, byte for byte.
- Photos from the issue reporter (eval only): unchanged, 11 of 20 values read, the same as 1.6.1. The small clock `12:00` on the issue image is still not read.
- Document output is identical to 1.6.1 on the development sets (Latin, real-PDF, financial, multi-script), on the receipt photos held apart from training and on the held-out sets, and so are 49 pictures from the cookbook; one held-out receipt photo no longer carries a stray display line.

## [1.6.1] - 2026-12-17

A patch for device-display reading (1.6.0). Pages that read as documents, and photos with no display on them, are read as before; the API is unchanged.

### Fixed

- **A pale display read as a single wrong digit.** On a photo of a display whose digits are pale against a dark bezel (a pale-blue LCD photographed on its side), the box around a readout was cut down to a thin strip across the tops of the digits, because the brightness cut-off was worked out for the whole photo and fell inside the pale digits. The recognizer then read slivers, and the page-turning search picked the wrong turn. The cut-off for such a readout is now worked out from the readout's own box when the first cut keeps less than half of its height. Such a photo now reads `36.0` for its large readout where it read `1`. The small clock beside the big digits (`12:00`) is still not read.
- **`OcrRegion.BlockIndices` could point past the end of `OcrPage.Blocks`.** Dropping stray marks from a display photo removed empty blocks without renumbering the regions that listed them, so a region on a photo of a clock held an index that did not exist. The indices now follow the blocks that are left.
- **A picture with no display on it could gain text it does not hold.** A short list, a notice or a line of Japanese with few words did not read as a document, so the display stages ran on it and replaced words with a stray `P` or `ON`. The display reading now stands only when a line inside a display region holds a number read with some confidence (a word with a digit that the recognizer scored 0.3 or more on its own scale); otherwise the page keeps its ordinary reading, as in 1.5.1. A readout that is only text (an "OFF" or a blank display) is therefore read as ordinary text too.

On the 111 real photos with 166 readouts (every photo read by models that never saw it), the share of readouts read exactly right is unchanged at 60.2 %, the share of characters read wrong is 30.4 % (1.6.0: 30.6 %), the share of readouts whose box is found is 54.8 % (54.2 %), and there are 4.8 extra lines per photo (4.8). Over the pool of about 1,000 display photos the share of boxes found is 65.7 % (65.6 %) with 3.6 extra lines per photo (3.4). Photos on which the display stages find no number in a display region read as ordinary text from now on; on about one in eight pool photos that makes no difference to the boxes found. Document output is identical to 1.6.0: the development sets (Latin, real-PDF, financial, multi-script), the receipt photos held apart from training and the held-out sets are read byte for byte as before.

## [1.6.0] - 2026-12-16

Reading device displays (seven-segment, LCD, LED and dot-matrix readouts) in photos. Document pages, photographed receipts included, are read exactly as in 1.5.1, byte for byte. Additive API.

### Added

- **Reading device displays in photos.** A photo of a meter, thermometer, scale, clock or monitor now returns its readouts as ordinary lines and words, with boxes and calibrated confidences, in pixels of the input image. Display regions carry the `display` role (`"display"` in page JSON). The API is unchanged: the same `Ocr`, `ToText`, `OcrRegions` and `OcrDocument` calls read it. `OcrOptions.RefineDisplays` (default true) turns it off; `OcrEngine.WithDisplayWindowFinder`, `WithDisplayRefiner` and `WithDisplayRecognizer` attach the models by hand. See `docs/device-displays.md`.
  - **How it works.** A window finder looks over the whole photo for display windows, a refiner finds the readout lines inside each window, and a display recognizer reads them. Big windows are also read again in four overlapping tiles; a line found only by a tile is kept when it is read at high confidence and holds a digit. The page angle search no longer replaces a reading that already shows readouts by a turned reading of printed text or noise. A page is first read as ordinary text, and a reading that looks like a document is the result (see below). Compared with 1.5.1 on our evaluation sets, the text, word boxes and confidences of 1,166 development pages (422 Latin, 216 real-PDF, 210 financial, 318 multi-script) and of 445 held-out pages (50 Latin, 40 financial, 355 multi-script) are identical, and so are 652 test pictures read with only the base packages. Of 183 photographed receipts held apart from training, 182 are identical and one now also carries a display line (a phone clock).
  - **All three models are optional.** `RecursiveAI.OneOcr.Models` embeds them when they are present at pack time (about 7 MB); without them the engine behaves as in 1.5.1. A photo with a display and no models reads as ordinary text, as before.
  - **Measured on real photos, out of fold.** On a set of 111 real photos with 166 readouts (small, dim and meter displays favoured), every photo read by models that never saw it or its near-duplicates, the engine reads **60.2 %** of the readouts exactly right (the value as shown, decimal point included), reads **30.6 %** of the characters wrong, and finds the box of **54.2 %** of the readouts (a found box overlaps the true one by at least half), with 4.8 extra lines per photo. The same set, other engines, stock models, black box:

    | engine | readouts read exactly right | characters read wrong | readouts found |
    |---|---|---|---|
    | this release | 60.2 % | 30.6 % | 54.2 % |
    | PaddleOCR PP-OCRv6 | 54.8 % | 47.4 % | 41.6 % |
    | PaddleOCR PP-OCRv5 server (en) | 54.2 % | 33.8 % | 58.4 % |
    | Apple Vision (accurate) | 31.9 % | 46.7 % | 58.9 % |
    | docTR | 24.7–28.3 % | | |
    | Tesseract | 3.0 % | | |
    | previous release | 6.0 % | 90.8 % | 5.6 % |

    We lead on readouts read exactly right and on characters read wrong; Apple Vision (58.9 %) and PP-OCRv5 server (58.4 %) find the boxes of more of the readouts, so we trail them there. The set is small (111 photos, 166 readouts) and the numbers carry that uncertainty. Photos of devices in cluttered scenes with small secondary readouts are the weak case: on the Wikimedia Commons part of the set the engine finds about 38 % of the lines.
  - **Pooled over about 1,000 real display photos from eleven sources** (out of fold): the box of 65.6 % of the readouts is found, with 3.4 extra lines per photo; 87.8 % of the lines on sources with printed digit truth read exactly right.
  - **Cost.** Document pages pay nothing beyond a count over their words. A photo that carries display readouts costs more than a page, because it is read as ordinary text first and then by the display stages: about 2.2 s per photo on one thread and 0.92 s on four threads on a 16-core desktop processor (the same photos take 0.89 s and 0.37 s without the display models), mostly the window finder and the refiner. Timed pages of the Latin document test sets are within 1 % of 1.5.1 at degree 1 and within 3 % at degree 4 (clean 517 ms, degraded 532, layout 684, phone 577, screenshot 195, receipts 228 per page at degree 1; the same builds, native ahead-of-time compiled, on the same machine). With the three models installed, peak memory on document pages grows by about 20 MB.
- Photos read as grain (twelve or more stray one-character readings below 0.7 confidence on one page, as happens on a device photo where no display was found) now drop those marks and their printed labels.
- **Photographed receipts and other documents are read as before.** A page is first read without the display stages; when that reading holds 20 confidently read words, 40 words of any confidence, or 15 confident words of which a fifth hold digits, it is the page and the display stages never run on it. Without this rule the window finder took parts of a receipt photo (a price column, a phone clock) for displays and changed the text of 55 of 250 receipt photos in a set of generated receipt photos held apart from training (the share of the true receipt text that was missed or misread went from 5.4 % to 8.7 % on one split and from 4.7 % to 10.3 % on the other). With it the text is identical on 245 of 250 of those photos and that share is 5.37 % and 4.70 % (1.5.1: 5.36 % and 4.70 %). The rule was picked on 389 further receipt photos. Pages that read poorly to begin with (under those counts) still go on to the display stages and can read differently from 1.5.1. Display photos now pay for the ordinary reading as well.

## [1.5.1] - 2026-12-16

A patch for `ReadTemplate`. The weights are the same as in 1.4.0, the API is unchanged, and `Ocr`, `OcrRegions` and every other reading are byte-identical to 1.5.0.

### Fixed

- **`ReadTemplate` misread the last characters of short fields on some templates.** An anchor of more than six words (a printed line such as "Show this pass at the front desk") could only be matched without its last words, because the matcher looked at runs of up to six words and 64 characters. The partial match put the anchor's centre off its box, and anchors spread down a page then tipped the fitted frame by a degree or more even on a page that sits straight. The fields were cut from the turned frame, so their text was resampled at a slant and the end of a field read wrongly (`30 June 202/` for 2027, `Daniel Okator` for Okafor) while `Ocr` and `OcrRegions` read the same box correctly. The matcher now takes runs of up to 24 words and 128 characters (the limit on anchor text), so long anchors are found whole and the frame is not turned; a template whose anchors are all short matches as before. Templates made by `BuildTemplate` benefit in the same way.

## [1.5.0] - 2026-12-15

Build a template from a reference image. Page reading is unchanged from 1.4.0 and the fifteen weight files are the same as in 1.4.0. Additive API.

### Added

- **Build a template from a reference image.** `OcrEngine.BuildTemplate` (with `Image`, path and bytes overloads, `BuildTemplateAsync` and the `image.BuildTemplate` extension methods) takes one reference image and the field boxes in pixels (`OcrReferenceField`, a rectangle or a quad) and returns an `OcrTemplateBuildResult`: the `OcrTemplate`, the printed labels it picked as anchors, and a read-back of the reference against the new template with each field's text. Anchors are lines outside every field box, confidently read, mostly letters, and unique on the page under the matcher `ReadTemplate` uses; a title-like line goes first and the rest are spread over the page. `OcrTemplateBuildOptions` sets the type, name, aspect ratio, anchor count range, minimum characters and confidence, whether anchors may lie over fields, the set to check against, and `Strict`. `built.AddTo()` and `OcrTemplateSet.With` put the template into a set, and `ToJson` saves it. New diagnostics `OCR509` to `OCR512`. See "Build a template in three steps" in `docs/regions-and-templates.md` and "Building a template from a reference" in `docs/spec/template-v1.md`.

## [1.4.0] - 2026-12-15

Documents lying in a photo: find a card, receipt or sheet in a larger picture, straighten it, and read templates on the straightened document. Two table-reading fixes change some page output (see Fixed); otherwise `Ocr` and `OcrRegions` read as in 1.3.0, and with the optional outline files left out the document search is the classical one of 1.3.0. Additive API.

### Added

- **Document outline and rectification.** `OcrDocuments.Find` / `image.FindDocument()` find the outline of a sheet or card (four corners and a confidence); `OcrDocuments.Quad` takes corners you know; `OcrDocuments.Rectify` / `image.RectifyDocument()` give the straightened picture with the sheet's shape recovered from the perspective (or a ratio you pass); `OcrEngine.OcrDocument` / `image.OcrDocument()` (with `Async`) read it and return every box and quad in pixels of the original image. Types: `OcrDocumentQuad`, `OcrRectifiedDocument`, `OcrDocumentResult`, `OcrDocumentFindOptions`.
- **A ranked outline search with optional learned models.** The search proposes outlines from a classical edge finder, a finder for pale sheets and four outline networks (one of them reads extra contrast and edge-line planes), and a candidate ranker picks the best and gives its probability as the confidence. The networks and the ranker (about 4 MB together) are optional files of `RecursiveAI.OneOcr.Models`; without them, or with `UseBundledModels` false, the search is the classical one and its output is byte-identical to a build without this feature. The model container reads networks with extra input planes.
- **`Strict` and `Permissive`.** `OcrDocumentFindOptions.Mode` (and `OcrOptions.DocumentFindMode` for template reads) picks how readily an outline is returned. `Strict`, the default, answers only when the best candidate is very likely the document; `Permissive` accepts lower probabilities, which finds more documents and also returns an outline for more pictures that hold none. `StrictRankerThreshold` and `PermissiveRankerThreshold` are the two fixed values, and `RankerThreshold` overrides them.
- **`ReadTemplate` straightens first.** New `OcrOptions.Rectification` (`Auto` by default, `Off` to disable) and `OcrTemplateResult.Document`. With a confident outline that leaves a margin, the template is matched and read on the straightened document; the image is also read as it is, and the straightened read is kept only when it matches a template better (`OCR507` when the image as it is wins or no template matches the straightened one). Images without a confident outline read as in 1.3.0. New diagnostics `OCR506` (straightened), `OCR507` (outline found, no template matched), `OCR508` (no outline). See `docs/regions-and-templates.md`.

### How well it finds documents

On 464 documents and 199 pictures without one, all real photographs the models were never trained on (cards, receipts, letters and notes, museum and archive scans, on tables and plain backdrops), next to Apple's document detection run as a black box at its confidence 0.3. "Within 2%" is the share of documents whose worst corner is within 2% of the picture's diagonal; a miss counts as wrong. The two thresholds were fixed on three of the four photo sets, so the first rows are not independent of the data; the fourth set was not used for any choice.

| | within 2% | median worst corner | false outlines on 199 pictures without a document |
|---|---|---|---|
| `Strict` (default) | 56.2% | 0.94% | 4 |
| `Permissive` | 63.1% | 1.16% | 32 |
| Apple document detection, confidence 0.3 | 60.1% | 1.33% | 23 |

Where Apple's detection is ahead (within 2%, Apple / `Permissive` / `Strict`): on the set the thresholds were not fitted to (94 documents, 45 pictures without one) 78.7% / 61.7% / 50.0%; on documents on museum and archive backdrops (56 documents, all in that set) 75.0% / 69.6% / 57.1%; on pale paper on pale surfaces (74 documents) 43.2% / 32.4% / 25.7%; and on blank sheets (8 documents) 37.5% / 25.0% / 12.5%. The search is ahead on corner precision (median error) and on false outlines in `Strict`. The check set contains no documents in plastic sleeves. A search takes about 90 ms per picture at four threads (230 ms at one), and about 280 ms (1 s at one thread) for larger pictures, on a 32-thread desktop CPU; the result is identical at every thread count and on every instruction path.

### Fixed

- **Table bands read line by line when their cells cannot be told apart.** A band whose rules and text give conflicting cell columns is now read line by line instead of cell by cell, which kept rows of some statements and invoices out of order.
- **A dotted rule between table rows is not a dot leader.** A run of dots counts as a leader only when the line has text on its row (`docs/spec/oneocr-page-v1.md`, "Text on the row"); dotted separators between rows are read as borders and no longer turn into words.

## [1.3.0] - 2026-12-12

Regions and templates: read chosen parts of an image, and pages against templates per document type. Page reading is unchanged from 1.2.2 and the ten weight files are the same as in 1.2.1 and 1.2.2.

### Added

- **Regions and templates.** `OcrEngine.OcrRegions` (and `image.OcrRegions`, with `Async` twins) reads parts of an image, each on its own: an upright rectangle reads as `Ocr` reads that crop, a parallelogram is resampled upright first, and words, lines and boxes come back in the pixels of the whole image. `OcrReadRegion`, `OcrRegionResult`; regions beyond the image are clipped or skipped with `OCR501`/`OCR502`. On top of it, `OcrEngine.ReadTemplate` (and `image.ReadTemplate`) reads a page against an `OcrTemplateSet`, several templates per document type, each with named fields in page-relative coordinates and printed anchor texts: the page is read once, the template whose anchors fit best is picked above a minimum score (`OCR503` and no fields read when none is; `OCR504` when two types are close), the fields are placed by the anchors that were found (shift, scale and a small turn) and read as regions. Templates are `oneocr.template` v1 JSON (`OcrTemplateSet.Load/Parse/ToJson`, [spec](docs/spec/template-v1.md), [guide](docs/regions-and-templates.md)), read as untrusted input with new `OcrLimits` (`MaxRegionsPerCall`, `MaxTemplateJsonBytes`, `MaxTemplatesPerSet`, `MaxTemplateFields`, `MaxTemplateAnchors`, `MaxTemplateTextLength`) and a fuzz target. Existing calls read byte for byte as before. Limit: very short fields (two characters) read less reliably on their own than inside a page.

## [1.2.2] - 2026-12-06

Fixes regressions of 1.2.1 and a repeated word on pages of other scripts. A Latin picture that the Latin recognizer reads poorly could come back with lines missing or empty, with only the default packages installed, and the last character of a line of Japanese, Chinese or Korean (and a hairline in Arabic text) could be treated differently from 1.2.0.

### Fixed

- **Latin pictures read as pages in a script nobody installed (regression in 1.2.1).** With only `RecursiveAI.OneOcr` and `.Models` installed, a page the Latin recognizer reads poorly (a small list, a row of words in a small font, a skewed page) was put to the bundled script identifier, which named its short or odd lines Arabic, Hebrew, Han or Hiragana with moderate confidence; those lines were left unread with `OCR114`, so the text came back short or empty, and `Languages = ["en"]` was the only way round it. A page is now taken for a page of an unread script only when lines the identifier names with confidence of 0.9 or more hold 60 % of the vote weight (pages of Arabic, Hebrew, Japanese, Korean and Persian text measured 0.83 to 1.0; the Latin pictures 0 to 0.37). Between 15 % and 60 % the page gets the angle search first and is left unread only if the search finds no better angle (a skewed Latin picture measured 0.37; Chinese and Japanese pages 0.15 to 0.6 in 40 % of cases). Pages in an unread script are still left unread with `OCR114`, with one cost: on the development sets with no family package installed, about 6 % of Chinese and Japanese pages (those the identifier is least sure of) are read as Latin noise again, as in 1.2.0, instead of being left unread. The sample pictures of the rotated-and-skewed, beam-search and low-confidence recipes read as in 1.2.0 again.
- **Last character of a line of Japanese, Chinese or Korean.** The rule that drops strokes and specks read as letters on pages of other scripts judged the last block of a line by the small ink box the recognizer's alignment gave it, and dropped it (`人` at the end of a Japanese line, `이` at the end of a Korean one). A confidently read block inside a line of such text now stays.
- **Hairline read as an Arabic digit.** A hairline between two lines of Arabic, which the retrained Arabic model read as `۲` with moderate confidence, is dropped like other strokes.
- **A word read twice at the end of a line in other scripts.** When the detector boxed the end of a line twice, both readings were kept on pages of other scripts (a clean two-line Hindi notice came back with `है` repeated after its first line). The rule that drops a repeated reading now runs on those pages too, and vowel signs and other combining marks count as letters when two readings are compared.

## [1.2.1] - 2026-12-05

Three retrained script-family models, and fixes to how pages in other scripts are read. Latin pages read exactly as in 1.2.0 on the development sets, but not in every case: with only the default packages installed, a Latin picture that reads poorly could lose lines (fixed in 1.2.2). On the sealed multi-script gate, 66 of 71 sets are now at or better than Tesseract best (1.2.0: 61); the losses and calibration misses stay named in the README.

### Changed

- **Retrained family models.** `RecursiveAI.OneOcr.Models.Arabic` 0.1.1 is fine-tuned on browser-rendered Arabic, Persian and Urdu web text (dots, word spaces and letter variants on web fonts). `.Models.Cjk` 0.1.7 is fine-tuned on ruby and bopomofo-annotated text, labelled with the base text only, and carries a reporting curve refit on page units. `.Models.Indic` 0.1.1 is weighted towards syllables and conjuncts and trained on browser-rendered lines, which helps Telugu, Kannada and Gujarati most. The Hebrew model and the script identifier are unchanged. The release holds all ten weight files under the names the pins give.
- **Reading order of Chinese and Japanese pages.** Pages written without spaces now read correctly when a row is cut into strips by wide gaps, when a paragraph ends before the column does, when lists run in columns, and when an infobox sits beside the text.
- **The command-line tool runs on any newer .NET.** `RecursiveAI.OneOcr.Tool` rolls forward across major versions and asks for 10.0.0; the package check enforces it.
- **README cost of installed families.** The README states the measured cost of installing family packages on a Latin page (a steady 4 to 17 % plus about 95 ms of model load), instead of an estimate.
- Package validation compares with 1.2.0.

### Fixed

- **Annotation marks beside ideographs.** A font that draws a pronunciation guide (bopomofo, pinyin, kana) beside every glyph made the ideograph recognizer read the guides as stray symbols between characters. Such stray symbols and lone lower-case letters are now dropped from lines of ideographs and kana when a line has several of them. A thin ideograph or kana is never taken for a stroke.
- **Strokes and specks on pages of other scripts.** Family recognizers read rules, strokes and specks as letters; these are dropped. Latin pages are untouched.
- **Pages in a script no installed family reads.** A page of that script is also found when the orientation decision turned it, and on engines with only some families installed.
- **Arabic letters.** Waw, dal, reh and zain are words of their own.
- **Chinese and Japanese words.** A word of a Chinese or Japanese line was one character, so text read `東 京 駅 の …`. A word is now a run of characters between gaps wider than 0.6 em, as `docs/spec/oneocr-page-v1.md` says, and the text of a phrase has no spaces inside it. The gap is measured between the glyphs' own places, since the network marks a character near its middle.
- **Markdown of vertical Japanese.** Columns of vertical text were headings whenever the layout model called them titles; a vertical block is now a heading only when its type is larger than the page's body text. Lines of Chinese and Japanese that wrap in a paragraph join without a space.
- **Pages in a script nobody reads.** With no family package installed, a page of Arabic, Hebrew or Indic text came back as Latin noise with no diagnostic, and with only some families installed, lines the identifier was fairly sure about (0.5 to 0.9) were read by a recognizer that does not know the script. Such lines are now left unread with `OCR114` (`OCR115` for vertical text). Pages the Latin recognizer reads with confidence are untouched and cost nothing extra. A Latin page the recognizer reads poorly could also be taken for such a page and lose lines; this is fixed in 1.2.2.
- **Family package descriptions.** Each of the four `RecursiveAI.OneOcr.Models.*` packages now says what it reads (it showed the development text), has its own package readme, and `tools/ci/check-packages.py` rejects the placeholder.

## [1.2.0] - 2026-12-04

Chinese (Simplified and Traditional), Japanese (including vertical text), Korean, Arabic, Persian, Urdu, Hebrew and nine Indic
scripts, through four new model packages: `RecursiveAI.OneOcr.Models.Cjk`, `.Arabic`, `.Hebrew` and `.Indic`. Latin pages read
exactly as in 1.1.0. The README's benchmark section has the sealed results per language, including the ten sets where
Tesseract's best models read better and the languages whose calibration misses the 0.05 target.

### Added

- **Several recognizers by script family.** A model container may list the scripts it reads (`scripts`, ISO 15924 codes; absent means Latin, Greek and Cyrillic), `OcrEngine.WithRecognizer(...)` adds a family recognizer, `OcrEngine.Scripts` lists what the engine reads, and calibration curves can be keyed by script code. Pages are routed per line: `OcrOptions.Languages` restricts or hints (BCP 47 tags), `OcrEngine.WithScriptIdentifier` takes a classifier (`IScriptIdentifier`), and without either the allowed recognizers compete on calibrated confidence. A script with no installed recognizer leaves its lines unread with a warning (`OCR114`, vertical text `OCR115`) instead of garbage. Words read by a family recognizer carry `OcrWord.Script` (page JSON `script`, only when set). An engine with only the bundled recognizer behaves as before.
- **Right-to-left and vertical text in the page model.** Lines with right-to-left letters are put in logical order (UAX #9, digits and Latin runs kept in order, brackets mirrored) in text, Markdown and JSON; vertical columns are read from a quarter-turned crop with quads mapped back and ordered right to left; scripts written without spaces get words cut at gaps wider than 0.6 em. Specified in `docs/spec/oneocr-page-v1.md` ("Scripts") and `model-container-v1.md`.
- **Searchable PDFs of right-to-left and vertical pages.** Right-to-left words are drawn in print order with their logical text as `/ActualText`; vertical columns lie on their quads.
- **Model packages by family.** `src/OneOcr.Models.Family` packs a recognizer as `RecursiveAI.OneOcr.Models.<Family>`; the files install into `oneocr-models/` beside the application and `OcrEngine.LoadBundled()` (or `WithInstalledRecognizers`) adds them, with no reflection, so trimmed and NativeAOT programs find them too.
- **Columns of vertical text and lines of unspaced scripts in the page stage.** With a recognizer for a script beyond Latin, Greek and Cyrillic installed, the reader finds columns of vertical text among the detected lines (including pages that mix a vertical body with horizontal headings and captions), joins pieces of one column or one line that the text map cut at character gaps, cuts apart columns the map joined, follows the ends of a column through letter-sized gaps, and keeps the marks that float above and below a line (Arabic dots, Hebrew points, the marks of Indic scripts). A page set in vertical columns is no longer turned a quarter by the classical orientation decision. Pages read with the bundled recognizer alone are decided exactly as before. Specified in `docs/spec/detector-v1.md`.
- **`oneocr ocr --families FILE,FILE --models DIR --languages ja,ar`**: the command-line tool reads pages with recognizers for other scripts, from model files or an installed-models directory, and with a language hint.
- **Grain on scans no longer reads as text in other scripts.** A line read by a family recognizer that holds only unsure marks, or one or two unsure characters, is dropped as noise (`docs/spec/oneocr-page-v1.md`, Noise filter). Latin pages are unchanged.
- **`LineScriptIdentifier`**: an `IScriptIdentifier` that runs a `script-id-v0` model (convolution blocks, mean over columns, linear layer, softmax with a fitted temperature; `docs/spec/model-container-v1.md`). With it, the page decides first: a vote over the identifier's answers for all lines (weighted by line width and confidence) tells a page of other scripts from a Latin one, and a Latin page is read exactly as with no other recognizer installed. `OcrOptions.Languages` replaces the vote. `oneocr ocr --identifier FILE`.
- **Half turns of pages in a script the Latin recognizer does not read.** The classical orientation decision no longer turns a Hebrew (or other non-Latin) page upside down because the Latin recognizer reads noise with more confidence that way: an installed recognizer that reads the page upright better overrules the turn.
- **The script identifier ships in the models package.** `RecursiveAI.OneOcr.Models` carries `script-id-v1` (320 KB, pinned by SHA-256), and an engine that gets a recognizer for scripts beyond Latin, Greek and Cyrillic (`WithRecognizer`, `LoadBundled`, installed families) runs the page vote by default; `WithScriptIdentifier(null)` turns it off. Latin-only engines never run it.
- **Latin-first reading without an identifier.** With several recognizers, no identifier and no `Languages`, a page is first read as an engine with only the bundled recognizer reads it. When at least 90 % of its characters are in words read with confidence 0.9 or more, that is the page (so a Latin page costs what it costs with no family installed and reads the same); otherwise the recognizers for other scripts read it.
- **Calibration curves for vertical lines.** A `calibration` or `report_calibration` script map may hold a curve named `<script>:vertical` (for example `Hani:vertical`); words on vertical lines use it when the file has one and the script's own curve otherwise. Files without such names behave as before (`docs/spec/model-container-v1.md`).

### Fixed

- **Marks cut from letters on pages set in large type.** On a page with lines read for other scripts, an unsure word (under 0.5) in a strip thinner than 0.6 of the median confident strip is dropped with no absolute height cap. The dots and hamza of Arabic at 300 dpi were read as stray Latin letters between the lines (Arabic reading order and content errors on a Chrome-printed page: 25 % / 11.5 % to 0 / 0).
- **Tall columns of vertical text that fail the run test.** With two or more columns found on a page, a very tall box about as wide as they are (0.6 to 1.6 of the typical column) is a column too: columns of small marks and sideways Latin were dropped as lines (Japanese vertical pages lost 8 to 17 % of their characters).
- **Memory of recognizers with large character sets.** The classifier no longer holds the `[steps, classes]` scores of a line: it runs a few steps at a time and keeps each step's winner and probability (bit-identical text, boxes and confidences). Peak RSS of CJK vertical pages at the default degree fell from 1.4 GB to 0.44 GB.
- **Memory growth between pages.** After a page the library runs one full collection when the heap has grown by 64 MB beyond what the last full collection left, so large arrays no longer pile up on hosts whose collector waits long; and every recognizer of an engine shares one scratch pool instead of keeping one each.
- **Installed families cost memory only when a page uses them.** `WithInstalledRecognizers` (and `LoadBundled`) validate each family file when it is added, drop the weights, and read the file again (against the same hash) on the first line the family reads; an engine with all four family packages reading Latin pages holds the weights of none of them (clean A4 page at four threads: about 320 MB peak with the families widened up front, about 270 MB now). A family file that changes after it was added is refused when it is first read.
- **Scratch pools keep 160 MiB by default** (`OcrLimits.MaxPooledBufferBytes`, was 64 MiB): a dense page at 48-pixel line height needs more than 64 MiB of page and line buffers at once, so every page allocated them again and the garbage piled up (Hebrew and Japanese vertical pages at the default degree: about 500 and 410 MB peak down to about 340).
- **The Hebrew recognizer no longer competes for unsure lines on pages that are not Hebrew.** On scans of Japanese text it read grain as letters with more confidence than the right recognizer had (Japanese scans with all four family packages installed: 8.28 % to 3.89 % CER; CJK alone 4.23 %). It still reads Hebrew pages, and any line the identifier is sure of.
- **The page vote has one rule: other scripts hold 30% of the weight.** The second rule (three lines named with 0.9 confidence holding 5%) turned a degraded Latin scan into a page of other scripts; non-Latin test pages never fell under 38.8%.

### Known limits

- Web-rendered Traditional Chinese pages: a stray symbol is often read before a character (CER about 73 % on the sealed web set, about Tesseract's level). Simplified Chinese and Japanese web pages read their text well but lose to Tesseract on reading order. Arabic web pages lose letter dots.
- Telugu, Kannada and Gujarati: word error rate behind Tesseract's best models on some sets (vowel signs and conjuncts).
- Calibration misses the 0.05 expected calibration error on Chinese, Japanese and Kannada (over-confident), and narrowly on Persian and Telugu.
- Not supported: Thai, Khmer and other scripts outside the four families, handwriting, curved-page dewarping and scene text.

## [1.1.0] - 2026-11-26

### Added

- **Searchable PDFs** (`RecursiveAI.OneOcr.Pdf`): `image.ToSearchablePdf(...)`, `SearchablePdf.FromImages/FromFiles/FromData` (many images or a multi-frame TIFF into one PDF) and `SearchablePdf.MakeSearchable` (PDF in, PDF out) put the page model's words on the page as an invisible text layer, so selection, search and copy match what the page shows. A JPEG is placed as its own bytes, bilevel pages stay 1-bit, nothing is re-encoded lossily, and rendering is unchanged. `MakeSearchable` leaves pages that already have trusted text exactly as they were, and replaces an invisible layer from an earlier OCR step instead of stacking another on it. PDF/A-2b output is an option. Output is deterministic. `PdfTextLayerWriter` is the low-level writer for one `OcrPage`. Specified in `docs/spec/searchable-pdf.md`.
- **`oneocr pdf`**: the command-line tool makes searchable PDFs. `oneocr pdf <images, folders or one PDF> --out file.pdf [--pdfa] [--title T] [--dpi N] [--keep-ocr-layer] [--degree N]`: several images or a multi-frame TIFF become one PDF, a PDF gets a layer on the pages that need one. One summary line on stdout, notes about the pages on stderr, bad input in one line with a non-zero exit.
- **Running headers and footers on OCR'd pages.** Blocks near the top or bottom edge that repeat across the pages of one call (page numbers count as the same text) get the header or footer role, so local Markdown drops them as it does for text layers. `OcrOptions.MarkHeadersAndFooters` (default on) turns it off.
- **Paragraph splitting.** A block is split at an inter-paragraph gap, a first-line indent, or a short line before a full one; list items never start a split.
- **Hanging-indent labels** (`(a)`, `1.`, clause numbers in a left column) are read together with their clause, not as a separate column.
- **Word and line offsets into text**: `OcrLine.GetWordSpans()`, `OcrPage.GetWordSpans()` and `GetLineSpans()` return `OcrTextSpan` values for the text the page joins.
- **Non-square pixels** (standard-mode fax, 200 by 100 dots per inch). The reader now takes the resolution down the page as well as across it (PNG `pHYs`, JFIF density, TIFF `XResolution` and `YResolution`, or the new `OcrOptions.VerticalDpi`). A page whose two resolutions differ by more than 5% is stretched to square pixels before it is read, a stretched 1-bit page is lightly smoothed, and every box and quad is mapped back, so coordinates stay in the pixels of the image you passed in. `OcrPage.VerticalUnitsPerInch` and the page JSON member `unitsPerInchY` (written only when it differs from `unitsPerInch`) carry the second resolution, and searchable PDFs use both, so a fax page has the shape of the paper. On generated standard-mode fax pages the share of amounts misread fell from 40–50% to 11–16%. New notes `OCR112` (stretched) and `OCR113` (declared resolutions not used). Pages with square pixels take no extra step.
- **`MakeSearchable` marks unreliable visible text with an empty `/ActualText`.** Visible text with a garbled or wrong character map used to stay in the file beside our layer, so extraction could show both. The shows that paint it are now wrapped in marked content (`/Span <</ActualText ()>> BDC … EMC`), so extraction and copy return the recognized words. No other byte of the page changes and rendering is identical.
- **A financial-document benchmark** in `bench/`: generators for statements (with running balances), invoices and receipts, degraded as scans, standard- and fine-mode fax, phone photos and tables; a slice of public US Treasury reports; and scorer v3.2 with *amount exact match* (every money value, date and account-like number read exactly) and statement running-balance reconciliation. The sets are fetched or generated by script and are not in the repository.

### Changed

- **Behaviour changes to know about.** Output of 1.0 can differ from 1.1 in these ways, all on purpose (amount forms are the next item):
  - *Reading order on multi-column pages* changes (see the item on columns below) where a short column or a title sits (next items); text and boxes of the words themselves do not change.
  - *Headers and footers are marked on OCR'd pages* (`OcrOptions.MarkHeadersAndFooters`, default on), so `ToMarkdown()` now drops running headers, footers and page numbers of scanned pages as it already did for text layers. Set the option to false for the old output.
  - *Blocks are split into paragraphs* at paragraph gaps, first-line indents and short lines before full ones, so a page can have more blocks than before.
  - *Pages with non-square pixels are stretched before reading* (fax): their text, boxes and page height differ from 1.0, which read them squashed. Pages with square pixels are unaffected.
  - *More words are found* on scans and phone photos (line ends, lone digits, small numbers); a page that lost a character at the end of a line in 1.0 now has it.
- **Amounts have one canonical form (behaviour change).** Money values always carry at least two decimals: `126` becomes `126.00` and `36.5` becomes `36.50` in extracted fields, in `GroundedField.NormalizedValue` and in local-versus-LLM comparisons. Quantities and percentages keep the shortest exact decimal (`2` stays `2`, `7.50` is `7.5`). Code that compared these strings to whole-number text should compare decimal values.
- **Columns of text next to a shorter column, or under a title.** A page of two or three columns of running text was read in slices when a title stood over the first column only, or when the first column went on below the end of the second (the short column landed in the middle of the long one). Columns of paragraphs are now read column by column, and a one- or two-line title over them is read first, on upright and tilted pages alike. Cards, grids and screens keep their reading.
- `oneocr ocr` reads files from their path, so the resolution a file declares reaches the page (it used to read the pixels only, and estimate the resolution from the text size).
- Indented `oneocr.page` JSON keeps bounds, quads and number lists on one line. The compact form is unchanged byte for byte.
- `RecursiveAI.OneOcr.Pdf` builds on `RecursiveAI.OnePdf` 1.25.0 (was 1.10.1).

### Fixed

- **Due date versus delivery date.** On an invoice that prints only a due date, the local model could tag it as the delivery date (`BT-72`). The label printed to the left of the value now decides between `BT-9` and `BT-72`.
- **Small numbers on photographed pages are no longer taken for noise.** On a phone photo of a statement the amounts and dates can be printed small, and the noise filter dropped every unsure word of a small line, so amounts came back as nothing at all. A word of digits and number punctuation (at least two digits) is now kept in a small line when the page has at least three of them. On generated phone pages the amount exact match rises by 0.2 to 0.5 points on top of the line-end change, and every other development set is unchanged. Specified in `docs/spec/oneocr-page-v1.md` (Noise filter).
- **Line ends on noisy scans.** A photocopied or JPEG-noisy scan is noisy enough to take the line finder's camera-photo path, which never followed a line's ink past the end of the detector's box. The box often stops a letter short, so the last digit of a number, a trailing minus sign or the first letter of a description was lost (`160.97-` read `160.97`, `447957` read `44795`). Ends are now followed on these pages as on clean ones, and a line that leans on its own (read along its axis) is cut from a strip that reaches past the detected component, so its ends can move too. On generated scans of statements, invoices and receipts at 150 to 300 dpi and 0.5 to 8 degrees of skew, the share of amounts read wrongly fell from 3.5% to 1.9% (character error 0.58% to 0.49%, word error 2.15% to 1.62%), and generated phone pages gain as well. Specified in `docs/spec/detector-v1.md` (Line ends).
- **Lone digits in table rows are read.** A quantity, a line number or a one-digit cell is too small for the detector's text map to cross its page threshold, so these digits were missing from the page (about half of the quantity cells on degraded financial scans, fax and phone pages). The detector's post-processing now also finds weak isolated marks in the rows of ordinary text and keeps what is read from them only when it is a run of at most four digits with confidence of 0.9 or more. Specified in `docs/spec/detector-v1.md` (Lone digits).
- **The minus sign of an amount is read.** On scans and phone captures the sign of `-1,370.35` or `4,981.95-` is a thin stroke a few pixels from its digits that lay just outside the crop the recognizer reads, so the amount came back unsigned. A line that starts or ends with a number is now checked for such a stroke past the end of its ink; when there is one, the line is read a second time with the stroke inside the crop, and the second reading replaces the first only if it differs by that one sign, so a sign is added only when the recognizer reads it and nothing else can change. On generated pages of statements, invoices and receipts (new seeds), lost minus signs fell from 25 to 1 of 255 on scans, from 70 to 58 of 164 on phone captures (the rest are blurred beyond reading) and from 19 to 11 of 295 on tables; on the development pages the amount exact match rises by 1.0 point on scans (94.5 to 95.6), 0.8 on tables and 0.2 on phone and fax pages, and reconciled statement rows by 3.4 and 5.5 points on scans and tables. Parentheses are not searched for. A few amounts in several thousand gain a sign they should not have (dust beside a number). Other test sets are unchanged except for two pages that gain a sign or dash printed in the text. Specified in `docs/spec/detector-v1.md` (Signs beside a number).


## [1.0.0] - 2026-10-31

First release.

### Added

- **Local OCR** (`RecursiveAI.OneOcr`): a pure-managed reader for scans, born-digital renders, screenshots and phone photos of flat documents, with no dependency beyond the base class library and `RecursiveAI.OneImage`. Latin (including the EU languages, Turkish and Vietnamese), Greek and Cyrillic in one recognizer. Page orientation (0/90/180/270) and deskew are on by default.
- **Deterministic output.** Text, boxes and confidences are bit-identical on AVX-512, AVX2, 128-bit vectors (SSE and NEON) and the scalar path, and at every degree of parallelism. The numeric rules are specified in `docs/spec/numerics.md`.
- **The page model** (`OcrPage`, blocks, lines, words, characters, tables, key-value pairs, a `Source` and a calibrated `Confidence` on every element) and its versioned `oneocr.page` JSON, which shares member names with OnePDF's `onepdf.extraction`.
- **Calibrated confidence.** A word's confidence is the probability that the word is exactly right, calibrated per script on held-out data.
- **Local Markdown** from the page model: headings, lists, pipe tables, with headers and footers dropped.
- **Document extraction**: `ExtractInvoice()`, `ExtractReceipt()` and `Extract<T>()` over a small local model that labels words on the page, so a value always carries the words and boxes it was read from. Invoice fields carry their EN 16931 business-term ids. The model ships in `RecursiveAI.OneOcr.Models.Documents`.
- **LLM vision** (`RecursiveAI.OneOcr.Llm`): Anthropic, OpenAI, OpenAI-compatible servers, Gemini and Azure OpenAI over a plain `HttpClient`. Every returned value is checked against the words on the page and comes back `Grounded`, `GroundedNormalized`, `Derived` or `Ungrounded`. Cost estimates and caps, routing between local models and the LLM, an `Offline` switch, a redaction hook and no-retention flags. Nothing leaves the machine unless you configure a provider.
- **Fine-tuning** (`RecursiveAI.OneOcr.Training`): recognition and extraction fine-tuning on your own documents, on the CPU, deterministic and resumable, with a review queue for lines the reader and the LLM disagree on.
- **PDF pages** (`RecursiveAI.OneOcr.Pdf`): text-layer words where a page has them, local OCR for scanned regions and image-only pages, one page model.
- **The `oneocr` command-line tool** (`RecursiveAI.OneOcr.Tool`): `ocr`, `train`, `eval` and `review`.
- **The model container**, a versioned binary format for weights, specified in `docs/spec/model-container-v1.md`; the bundled recognizer, page detector and language models are embedded in `RecursiveAI.OneOcr.Models` and checked against their SHA-256 pins on every load.
- Parsers for model files, images, page JSON, PDFs, review files and LLM responses are bounds-checked, run under limits checked before anything large is allocated, and have fuzz targets. NativeAOT and trimming are supported.

### Known limits

- Not supported: CJK, Arabic and Indic scripts, handwriting, curved-page dewarping and scene text.
- The README's benchmark tables list every category where a competing engine reads better than OneOcr.
- A NativeAOT build for x64 needs an instruction-set level of at least `x86-64-v3`; the package sets it by default. Below it the reader runs its exact scalar path, about a hundred times slower, with the same text.
