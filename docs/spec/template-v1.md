# Template documents and matching, version 1

Status: current. A template says where the fields of one kind of page are and which printed texts identify it. A template set holds any
number of templates, several per document type (the two faces of a card, the layouts of different issuers). The reader picks the template
that fits a page, places its fields on the page from the printed texts it finds, and reads each field as a region of the image.

## The document (`oneocr.template`, version 1)

UTF-8 JSON, one object.

```json
{ "format": "oneocr.template", "version": 1, "minScore": 0.6,
  "templates": [
    { "type": "id-card", "name": "issuer-a-front", "aspectRatio": 1.586, "aspectTolerance": 0.1,
      "anchors": [ { "text": "IDENTITY CARD", "box": [0.30, 0.05, 0.70, 0.12], "weight": 3 },
                   { "text": "Surname", "box": [0.06, 0.24, 0.20, 0.29] } ],
      "fields":  [ { "name": "surname", "box": [0.05, 0.28, 0.65, 0.40], "singleLine": true, "margin": 0.5 },
                   { "name": "number",  "box": [0.55, 0.62, 0.95, 0.74], "languages": ["en"] } ] } ] }
```

| member | type | meaning |
|---|---|---|
| `format` | string | `"oneocr.template"`, required |
| `version` | integer | `1`, required |
| `minScore` | number | above 0, at most 1; the lowest score with which a template is picked. Default 0.6 |
| `templates` | array | required; objects as below |
| template `type` | string | what the page is; required, not blank |
| template `name` | string | which layout of the type; required; `(type, name)` is unique in the set |
| template `aspectRatio` | number | page width over height as drawn; positive. It also sets the frame the boxes are drawn in (see Frame). Optional |
| template `aspectTolerance` | number | relative tolerance of the aspect ratio, above 0, at most 10. Default 0.1 |
| template `anchors` | array | optional; objects with `text` (required, at least one letter or digit), `box` (optional, `[left, top, right, bottom]`) and `weight` (positive, default 1) |
| template `fields` | array | required, at least one; objects with `name` (unique in the template), `box`, and optionally `singleLine` (bool), `margin` (0 to 4, default 0.5), `languages` (BCP 47 tags, at most 64) |

All boxes are `[left, top, right, bottom]` in **page-relative coordinates**: 0 to 1 of the page's width across and of its height down,
top-left origin, `0 <= left < right <= 1` and `0 <= top < bottom <= 1`. Numbers are finite JSON numbers. Strings are at most
`OcrLimits.MaxTemplateTextLength` UTF-16 units.

**Reader rules.** The input is untrusted. It must be valid UTF-8 without a byte order mark, with no lone surrogate escapes, no comments, no
trailing commas and no repeated member in one object. Members the format does not name are ignored (so later additive members do not break
old readers). Nesting is limited by `min(OcrLimits.MaxJsonDepth, 8)`. Before anything is built the reader checks the size
(`MaxTemplateJsonBytes`, 4 MiB) and the counts of templates (`MaxTemplatesPerSet`, 256), fields (`MaxTemplateFields`, 256) and anchors
(`MaxTemplateAnchors`, 32) against `OcrLimits` and throws `OcrLimitException`; every other fault is an `OcrFormatException`. A set reads
and writes back to the same bytes (the writer emits members in the order of the table above and omits those at their default).

## Matching

The page is read once (`OcrEngine.Ocr`, the call's options). Its words give the **runs** of the matching: in each line, every stretch of
up to 24 consecutive words whose letters and digits (case folded, spaces and punctuation dropped) make at most 128 characters (the limit on anchor text), so an anchor printed as a whole sentence is found whole.

**Anchor search.** An anchor's text is normalized the same way. A run is a candidate for the anchor when its word count differs by at most
one from the anchor's, its length is within 0.6 to 1.4 times the anchor's, and its **similarity** `1 - edits / longer length` (Levenshtein
distance on the normalized strings, counted in UTF-16 units) is at least 0.75; anchors of four characters or fewer must match exactly. The
edit-distance work of a call is bounded (200 million cells); an anchor the bound stops short of counts as not found and the result says so.

**Frame.** A template's frame has height 1 and width `aspectRatio` (the page's own aspect ratio when the template gives none); a box
`(l, t, r, b)` is the frame rectangle `(l*A, t, r*A, b)`. Frame units are equal across and down, so a similarity (scale, turn, shift)
maps the frame onto the image without distortion. Draw boxes on a page of the template's aspect ratio (a card photographed with margins is
still a card) and give `aspectRatio`.

**Placement.** Before any anchor is found the frame is taken to fill the image as far as its shape allows, centred. Then, for each anchor
that has a box, the candidate with the highest `similarity - 0.5 * distance / radius` is taken, where `distance` is from the candidate's
centre to the anchor box centre as the placement puts it and `radius` is half the image diagonal; candidates beyond the radius are
ignored. The anchors taken (at least two) give the placement by least squares: the similarity `z' = a z + b` (complex numbers; `a` carries
scale and turn) that minimizes the squared distances between the anchors' box centres and the centres of their candidates. The scale must
lie within 0.1 to 10 times the initial one; a turn under 0.15 degrees is taken as none, so a straight page is cropped, not resampled. If
three or more anchors are in use and the worst lies farther from its place than 6% of the frame height, it is dropped and the fit redone.
Once placed, each anchor takes again the candidate nearest to its place within 0.2 frame heights, and the fit is redone. One anchor with a
box gives a shift, with the scale taken from the ratio of the candidate's width to the box's width when that lies within 0.2 to 5 times the
initial scale. With no box-anchor the placement is the initial one.

**Score.** `score = anchorTerm * fitTerm * aspectTerm`, clamped to 0..1.

- `anchorTerm` is the weighted mean over all anchors of `similarity` for the anchors in use or without a box, and 0 for those not found or
  dropped. A template with no anchors has 0.65, so it can be picked only on its aspect ratio and only when the set's minimum score is not
  above that.
- `fitTerm` is `1 - 0.5 * min(1, rms / 0.08)` for two or more anchors in use, where `rms` is the root mean square distance of the anchors
  from their places in frame heights, and 1 otherwise.
- `aspectTerm` is 1 while `|ln((W/H) / aspectRatio)| <= ln(1 + aspectTolerance)` and falls linearly to 0.8 at twice that tolerance.

The best template whose score is at least `minScore` is **picked** (the earliest in the set on a tie). When two templates of different
types score within 0.05 of each other, the pick stands and the result carries a warning (`OCR504`). When none reaches the minimum, no
template is picked, no field is read and the result carries `OCR503`; the library does not guess.

## Reading the fields

The picked template's placement maps each field box to a parallelogram in image pixels (corners 0, 1 and 3 are those of the box mapped; a
placement with no turn gives an upright rectangle). Each becomes an `OcrReadRegion` with the field's `singleLine` and `languages`, with `DropSpecks` set, and with a blank margin of `margin` times the field's height in pixels, and all are read through
`OcrEngine.OcrRegions` with the call's options. The result's `Alignment` is the placement composed with the frame scaling: the map from
page-relative coordinates to image pixels.

## Straightened documents

The format does not change. When `ReadTemplate` finds a confident document outline (`OcrOptions.Rectification` `Auto`, see
`docs/regions-and-templates.md`), "the image" in the sections above is the straightened document: an upright picture of the outline's
own size and shape. Frame placement, anchor matching and field reading run on it unchanged, and `OcrTemplateResult.Alignment` maps
page-relative coordinates to pixels of that picture. The fields' words and boxes, and `Page`, are then carried back through the plane
projection into pixels of the original image (a word's quad holds its projected corners, its box their upright bounds). If no template
reaches the minimum score on the straightened document, the original image is read as it is. The image is also read as it is when an outline is found, and that read is kept when its best template score is not at least 0.02 below the straightened read's.

## Building a template from a reference

The builder (`OcrEngine.BuildTemplate`) writes a template from one reference image: the caller gives the fields as boxes in pixels, and
the anchors are chosen as follows. Nothing here changes the format or the matching; the builder uses the matcher's own search to test its choices.

**Frame.** The reference is read once with the caller's options and is not straightened. Page units are its pixels. A field box is cut to the
image and divided by its width and height; its aspect ratio is the caller's, or the image's width over height.

**Texts.** Each line of the page is a printed text; a line whose words are separated by a gap wider than 1.5 line heights is split into one
text per part (two labels on one row). Vertical lines are skipped. A text's box is the union of its word boxes, its confidence the mean word
confidence weighted by length, and its normalized form the letters and digits of the text in lower case (as `Matching` compares them).

**Eligible texts.** A text is eligible as an anchor when all of these hold:

- its normalized form has at least `MinAnchorCharacters` (default 4) characters, of which at least 3 are letters and at most a quarter digits (values such as dates, amounts and numbers differ between documents), and its text is no longer than the limit on anchor text;
- its mean confidence is at least `MinConfidence` (default 0.9) and no word is under 0.6;
- it does not overlap a field box: at most 2% of its area lies inside one (unless `AllowAnchorsOverFields`). Text that lies at least 80% inside a field is the field's value; text that a field cuts partly is a printed label the field will also read, and the build says so (`OCR512`);
- it is unique: searching the page for the text with the matcher's own search (runs of up to 24 words of a line, word count within one of the text's, similarity at least 0.75 after dropping case, spaces and punctuation) finds no run other than the text itself (a run that lies at least 30% over the text's box is the text). A search that reaches its work bound counts as not unique.

**Choice.** A text at least 1.25 times as tall as the median text, whose centre is in the top 30% of the page and that shares no rows with another text is title-like; the title-like text with the greatest height and nearest the top is taken first, with weight 3 (every other anchor has weight 1). Further anchors are chosen one at a time by farthest-point choice in the frame (page height 1, width the aspect ratio): each step takes the eligible text that maximizes (distance to the nearest anchor chosen so far) × quality, where quality is the confidence times min(1, normalized length / 10) times up to 1.5 for taller text; the first step with no title measures from the page centre. Choice stops at `MaxAnchors` (default 6, at most the limit), or, once `MinAnchors` anchors (default 3) are chosen, when the best remaining text lies within 0.12 page heights of an anchor. Ties are broken by text, and the anchors are written in reading order, so the same reference gives the same template at any degree of parallelism.

**Warnings.** Fewer anchors than `MinAnchors`, fewer than two, or a farthest pair closer than a quarter of the frame's diagonal raises `OCR509`: the matcher can place the template by shift only, or poorly.

**Self-check.** Unless `SelfCheck` is false, the finished template (with the set in `Against`, if given) is matched on the reference page that was read for the build, without straightening, and its fields are read as `ReadTemplate` reads them. The report says whether the new template was the one picked and its score (`OCR510` when not), and each field's text (`OCR511` for an empty one). With `Strict`, any of these warnings throws `ArgumentException`.
