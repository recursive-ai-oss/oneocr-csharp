# oneocr.page, version 1

The JSON form of an OCR result: pages of blocks, lines, words and characters, with the layout elements a layout model can add
(regions, tables, key–value pairs). It is written by `OcrPageJson.ToJson`/`Write`, read by `OcrPageJson.Read`/`Parse`, and is
deterministic: the same pages give the same bytes on every platform and path.

It is built on the OnePDF `onepdf.extraction` JSON (member names, order, rounding, text joining). Every member that has a
counterpart there keeps its name, its place and its meaning; what OCR needs beyond that is added at the end of each object.
Three things differ on purpose, and a converter must handle them:

1. **y runs down.** Origin at the top-left of the page, x to the right, y down. `onepdf.extraction` is y up.
2. **Box order is `[left, top, right, bottom]`** (OnePDF: `[left, bottom, right, top]`). With y down, `top <= bottom`.
3. A word has no `glyphs` list: OCR has no glyph indices. It has `chars` instead (below).

## Format

- `format` is `"oneocr.page"` and `version` is `1`. A reader must check both. New members keep the version; renaming, removing
  or changing the meaning of a member raises it.
- UTF-8, no byte-order mark (a reader rejects one). Strings are escaped the way OnePDF's writer does (the relaxed .NET JSON
  encoder: text in the Basic Multilingual Plane is written as it is, characters beyond it as `\uXXXX` surrogate-pair escapes).
  Unpaired surrogates are written as U+FFFD.
- Numbers: coordinates, sizes and `unitsPerInch` are rounded to **three decimals**, confidences to **four**, `toPdf` entries to
  **six**; ties to even; invariant form, no exponent, no trailing zeros; negative zero and non-finite values are `0`. Integers
  are plain.
- Member order is the order below. Whitespace is insignificant.
- Duplicate member names are an error. Unknown members are ignored by a reader (they may be additive members of a later minor
  revision).

## Coordinates

Page units: pixels for images, points for PDF pages. `unitsPerInch` says how many units make an inch (the image's DPI, or an
estimate, with a diagnostic, when the caller gave none; 72 for PDFs). When a path, stream or bytes are given to `OcrPages`, the file's own
resolution is used: PNG `pHYs` (unit metre), JPEG JFIF density (units 1 = per inch, 2 = per centimetre) or the first TIFF directory's
`XResolution` with `ResolutionUnit`; only the first 4 MiB are looked at and a value outside 10..10000 is ignored. The same headers
also give the resolution down the page (PNG `pHYs` second value, JFIF second density, TIFF `YResolution`; a TIFF without one is square), which
becomes `unitsPerInchY` when it differs (see "Non-square pixels"). `toPdf`, present only for pages that came from a PDF, is
the matrix `[a, b, c, d, e, f]` taking a point `(x, y)` of this page to PDF user space: `x' = a x + c y + e`,
`y' = b x + d y + f`.

## Shape

```
{
  "format": "oneocr.page", "version": 1,
  "pageCount": <int>,                 must equal the length of "pages"
  "pages": [ Page, ... ]
}

Page = {
  "index": <int>, "width": <number>, "height": <number>,
  "unitsPerInch": <number>,
  "unitsPerInchY": <number>,          optional, written only when it differs from unitsPerInch
  "toPdf": [a, b, c, d, e, f],        optional
  "orientation": 90 | 180 | 270,      optional, written only when not 0
  "skew": <number>,                   optional, written only when not 0
  "diagnostics": [ <string>, ... ],   the messages only; the API also has a stable code and a severity per diagnostic, which the JSON does not carry (a reader gives them code "OCR000")
  "text": <string>,                   blocks joined by "\n\n", lines by "\n", cells by "\t"; derived, ignored on read
  "blocks": [ Block, ... ],           reading order
  "regions": [ Region, ... ],
  "tables": [ Table, ... ],
  "keyValues": [ KeyValue, ... ]
}

Block = {
  "role": "body" | "header" | "footer",
  "table": <bool>,
  "bounds": [l, t, r, b],
  "lines": [ Line, ... ],
  "source": "ocr" | "textLayer" | "llm",
  "confidence": <number 0..1>,
  "quad": [x0, y0, x1, y1, x2, y2, x3, y3]       optional
}

Line = {
  "direction": "ltr" | "rtl", "vertical": <bool>,
  "bounds": [l, t, r, b],
  "cells": [ <int>, ... ],            indices into "words" where a cell starts; first is 0; empty only without words
  "text": <string>,                   words joined by " ", cells by "\t"
  "words": [ Word, ... ],
  "source", "confidence", "quad"      as in Block
}

Word = {
  "text": <string>,                   logical order, never empty
  "bounds": [l, t, r, b],             ink extent for recognized words
  "visible": <bool>,
  "source": ..., 
  "confidence": <number>,             calibrated probability the word is exactly right
  "rawConfidence": <number>,          uncalibrated (mean of the characters' largest softmax probability)
  "chars": [ Char, ... ],             optional
  "quad": [...],                      optional
  "script": <string>                  optional, ISO 15924 code; see "Scripts"
}

Char = {
  "text": <string>, "bounds": [l, t, r, b], "confidence": <number>, "source": ...,
  "approximate": <bool>,              true when the horizontal edges come from CTC alignment, not the glyph outline
  "quad": [...]                       optional
}

Region = { "role": "text"|"title"|"list"|"table"|"figure"|"header"|"footer"|"formField"|"checkbox",
           "bounds", "confidence", "source", "blocks": [ <block index>, ... ], "quad" optional }

Table = { "bounds", "rows": <int>, "columns": <int>, "cells": [ Cell, ... ], "confidence", "source",
          "block": <block index>, "quad" optional }
Cell  = { "row", "column", "rowSpan", "columnSpan", "bounds", "words": [ <word index>, ... ] }

KeyValue = { "key": [ <word index>, ... ], "value": [ <word index>, ... ], "bounds", "confidence", "source" }
```

**Orientation and skew.** `orientation` is how far the page content was turned clockwise from upright when the image was read:
90 means the tops of the lines point to the right. `skew` is the tilt, in degrees (three decimals), of the text lines that was
removed before reading, positive when the lines descend to the right; it is within 45. Both are additive members of version 1, written
only when they are not 0 (so a page that needed neither has the same bytes as before) and read as 0 when absent. A reader rejects an
`orientation` other than 0, 90, 180 or 270 and a `skew` beyond 45 with `OcrFormatException`. All coordinates stay in the image as
given, whatever the turn; text that was turned or straightened carries a `quad` (corners in the text's own frame: top-left, top-right,
bottom-right, bottom-left), and its `bounds` is the box around the quad. How the turn and tilt are found and mapped back is in
`page-orientation-v1.md`. Pages from a PDF have neither member.

**Lines read along their own axis.** A line whose own lean differs from the page's (after any page-wide deskew) carries a `quad` on its
words, characters and the line even when the page itself was not turned or straightened: the quad is the line's tilted rectangle, and
`bounds` is the box around it. Straight lines carry none, as before. See `detector-v1.md`, "Line axis".

**Word index.** Words of a page are numbered in reading order: blocks in order, lines in order, words in order, from 0.
`words` of a cell and `key`/`value` of a key–value pair refer to that numbering. Block indices count from 0 in `blocks`.

**Line confidence** is the words' calibrated confidences averaged with each weighted by its character count; **block
confidence** averages its lines weighted by their word counts; both are 0 without words.

## What the reader checks

Everything is checked before the structure it guards is built. Errors are `OcrFormatException` (shape, types, ranges, indices,
unknown names for `role`/`source`/`direction`, the format and version members, a byte-order mark, invalid JSON, duplicate
members, `pageCount` disagreeing with `pages`, non-finite numbers, a box with `right < left` or `bottom < top`, probabilities
outside 0..1, `cells` not starting at 0 and strictly increasing, indices out of range, spans leaving the table) and
`OcrLimitException` (document bytes, `MaxJsonDepth`, pages per call, blocks, lines, words, characters and other elements per
page, string length; see `OcrLimits`). Nothing else leaves the reader.

## Reading order

Local OCR finds text lines as ink strips, then arranges them with the algorithm of OnePDF's text layout (recursive X–Y cut
over the strips, Nagy & Seth 1984; whitespace columns; line merging; grid detection for tables), applied to OCR words instead
of PDF fragments:

- Strips are found by a recursive X–Y cut of the ink mask: a vertical gutter at least 1.25 line heights wide that runs through
  at least 2.5 lines splits columns; rows inside a column split at gaps of half a line. Ruling lines are removed from the mask
  first. A page with no gutter and no rule is read as one column exactly as a single-column page always was.
- Strips on one row from different columns join into one line when their vertical centres agree within 0.3 em.
- A horizontal cut is refused when more than one column lies in the region and a column has text on both sides of the gap
  (columns that share paragraph gaps are not interleaved).
- Sections of columns are cut as a whole. When the horizontal cut would run through a page with several columns, every empty band
  that crosses all of them (paragraphs that end at the same height) would cut the columns into slices read left, right, left,
  right. Consecutive bands that share an empty vertical stripe of at least 1.25 em are therefore merged back into one section,
  which is then cut into its columns. A section that would be a table is not merged.
- Narrow gutters (`LayoutParameters.Soft*`). Print gutters are about one em of the font, a little over the measured text height, so
  a gutter of 1.25 text heights is missed by a pixel or two on tightly set pages and more on blurred scans, and the page was read
  row by row across its columns (the cells of one line joined by tabs). When a region has no stripe of 1.25 text heights and no
  fragment of any of its lines crosses a stripe of at least 0.4 text heights, and the region has at least 10 distinct lines, it is
  cut there into columns if every column has at least 5 distinct lines and the widest quarter of its fragments is at least 12
  text heights wide (full lines of running text; a column of bullets, labels or table cells is not). These columns skip the
  label, table, sidebar and tied-row rules and are read one after the other, top to bottom. Regions that already had a stripe of
  1.25 text heights are cut exactly as before. The bar is 0.4 and not higher because word boxes are ink extents, a little short of
  the print: a page whose gutter measured 0.46 text heights was just under 0.5 with one detector and over it with another, and
  its columns flipped. A stripe that nothing in a dozen lines touches is not a gap between words, so the lower bar costs no
  false cuts on the tune sets.
- Gutters with a few words in them (`LayoutParameters.Robust*`, `ReadingOrder.Columns.cs`). On scans a stray word, a speck read as a
  word, or a justified line that runs a few pixels into the next column keeps every stripe from being empty. When a region of at
  least 30 distinct lines still has no cut after the narrow-gutter rule, the words of the region are swept left to right counting
  how many cover each position. A stripe is a run, inside the text (not at its margins) and at least 0.2 text heights wide, where
  at most a tenth of the peak count (at least one word) lies, and where the mean count over the 3 text heights on each side is at
  least a quarter of the peak (text stands up to it on both sides; the ragged right edge of long lines, with a few longer lines
  reaching beyond, is not a gutter). Its position is the middle of the longest run at the lowest count. If no stripe leads to a cut,
  the sweep is repeated with the words' positions sheared, x minus k times the height of the word's centre, for k = 0.0025 to
  0.0125 in steps of 0.0025, both signs, least lean first (a skew of up to 0.7 degrees: a page is deskewed before it is read, and
  the estimate leaves a little lean, so the gutter is clear along its slant but no vertical stripe is empty from top to
  bottom). The first k that gives columns is used; the upright reading is always tried first, so pages that had columns keep
  them. Words are assigned to
  columns by their centres, and a fragment that runs across a stripe is cut between its words. The columns must pass the same
  running-text test as above (5 lines, widest quarter at least 12 text heights) and be at most 1.6 times as wide as each other
  (a wider group has a gutter missing in it); if not, the stripe with the most words in it is dropped and the rest tried again,
  until none is left. When more than a tenth of the lines (at least 5) have words on both sides of a stripe, the region is not cut
  into columns here at all: a table or figure across the columns is cut off by the horizontal cut first. Regions that had a cut by
  the earlier rules are cut as before.
  *Header and footer.* Before the stripes are sought, a band of at most 5 distinct lines at the top (bottom) of the region, set
  off from the rest by an empty band of one text height (fragments of any region, not only of one detector region), is read
  before (after) the columns when its fragments fill at most 40% of the region's width on each line and it either spans at
  least 60% of that width or is a single line (a footer of a few labels, or a page footer at the left, not the first lines of two
  columns). A region of at least 30 lines that has no cut at 1.25 text heights has such a band cut off first, before the
  narrow-gutter rule, so that a footer at the left is not taken for the end of the left column. A line with words on both sides of a stripe is also a
  header (footer) when at most 5 lines lie above (below) it, or a tenth of the lines when an empty band of half a text height sets
  it off from the lines below (above); every fragment from there outwards, within half a text height of the line, goes with it.
  The header and footer groups are cut as ordinary regions.
- Specks between columns. A group of at most 2 fragments, and at most 3% of the fragments, that the 1.25 em cut leaves between
  two others in a region of at least 30 fragments (a mark in the margin, a noise word) is not a column when it lies inside the
  vertical extent of the nearer neighbour, at least 2 text heights from its top and bottom: it joins that neighbour. Without
  this it looks like a column embedded between parts of another and the page is read in bands. A menu item at the top of a screen
  is not inside anything and stays a group. When the cut leaves only two groups, one of them such a speck at the edge of the
  region (a mark in the left or right margin), the speck is cut off on its own and the text is cut into columns in its turn,
  skipping the band reading that a group embedded in another would bring: with it, the paragraph gaps two columns share cut the
  page in slices (left slice, right slice, next left slice).
- Screens and forms (`ReadingOrder.Sections.cs`). When a region has empty vertical stripes and is not a table, these rules
  decide whether the columns are the structure, in this order:
  1. *Header row*: the topmost band is read first, whole, when it is at most 2.5 em tall, has at least two fragments, spans at
     least 60% of the region's width and is separated from the rest by at least 2.5 em (a menu bar whose last item lines up with
     the body's right column). The label row of a field grid has a smaller gap and is not taken.
  1b. *Title over columns*: the topmost band is read first, whole, when it is one or two lines of one fragment each, is separated
     from the rest by at least 1 em, and the rest cuts at a full gutter into columns that are all running text (below). A title
     that spans the columns reaches into the cut of the middle one, and a title over the first column is part of that column;
     without this rule either one is read after the first column.
  1c. *Sidebar*: the first column is read before the rest when it has at least three single-fragment lines at an even pitch (each
     gap within 30% of the median), is at most 35% of the region's width, the body starts within 25% of the width after it, and
     at most half of its lines (and half of the body's lines) share a line with the other side. A label column with its values
     has partners on both sides, or far off, and is not a sidebar. The menu bar, the sidebar and the cells of a row of fields
     are marked standalone: no detected table region merges them into a table.
  2. *Tied rows*: the region is cut at empty bands of at least 1.5 em, bands being joined across a gap of at most 0.8 of both
     neighbouring gaps (the label above its value inside one cell). If the smaller column is not the first one, has at least
     three items in at least half as many bands, and every band holding one of them also holds other text, the bands are read
     in order and each is cut into its columns: a setting then its value, a field's label and value then the next field. A narrow
     first column (a sidebar) is read before the body instead.
  3. *Embedded column*: if one column lies wholly between two parts of another (text at least 2 em above and below it), the
     columns are not the structure and the bands of rule 2 (or, without them, of half an em) are used (cards between a title
     and a list). Columns that are all *running text* are exempt: a column of at least 5 lines whose widest quarter of fragments
     are at least 12 em wide, with no gap between its lines of 3 em or more, is a column of paragraphs, and a first column that
     goes on below the end of the second, or has a title above it, is not a card between two parts of it. Cards, field groups
     and the sections of a screen have wide gaps between them, so they keep the rule.
- Fields. A label above its value is a cell; the cells of a row of fields (equal numbers of fragments in a label line and the
  line under it, each value starting within 2 em of its label) are read one cell at a time, left to right, not all labels and
  then all values. This is applied to the last two lines of a region (under at most one single-fragment heading) and to pairs
  of bands whose gap is at most 0.8 of the gap after the pair (before it for the last pair). Labels that end in a colon
  ("Total: 45.00") are list rows, not fields.
- Rows of `label: value`. A column whose fragments mostly (60%) end in a colon is a label column. With one label column and
  one or more value columns, rows are read across even when there are only two, and uneven spacing does not make them fields.
  With several label columns (two blocks side by side) each label column and the columns up to the next form a block; the
  blocks are read one after the other, each across its rows. A run of bands is not merged into a section of columns when one
  of its columns is made of cells (one or two lines at a time, with gaps of at least 3 em between them).
- A table needs more than most of its rows having several fragments: its columns must also be filled in 60% of the rows on
  average (short blocks side by side that share a few rows are not columns), no row of fragments may be 1.6 times taller than the
  median, nor set in a text size 1.6 times that of another row (a card's large number), and the distance between consecutive lines must not alternate short and long by a factor of
  1.25 or more (a label above its value). These tests only remove tables that the earlier tests accepted.
- A run of rows whose cells align in columns is a table block: `table` is true, each line is a row, and a `Table` entry carries
  its cells. Table `confidence` is the share of rows with more than one cell and is not calibrated.
  Tables drawn with ruling lines, and tables in a detected `table` region, get spans, empty cells (`words: []`) and multi-line
  cells; see `table-structure-v1.md`. The members are the same.
  In a table cut into rows by rules, a cell of several lines is read whole (its lines top to bottom) before the cell beside it, so the
  text of a row comes cell by cell, not line by line across the cells; the lines of one cell are joined by a space in the `Line.text` of the
  band's row.

Word boxes are the ink extent inside the horizontal range the recognizer aligned the word to. Character boxes tile that
range by the alignment of the network's output and carry `approximate: true`.

### Pages in scripts written without spaces

Web pages in Chinese and Japanese break the habits of the Latin analysis in three ways. The rules below apply to a region only when one of
its words has a script written without spaces (`Hani`, `Hira`, `Kana`, `Thai`) and a character of it (a stray mark that a recognizer for
ideographs read on a page of another script does not count), so pages in every other script read as they always did.

- **Gaps inside a line.** A detector box that a wide gap cut into two strips of one region (a stripped footnote mark leaves a few em of space
  inside a paragraph) is one line when the strips lie on one row and do not overlap sideways, and its fragments are read left to right.
  Kept apart, the strip whose centre was a pixel higher was read first even when it lay to the right. Exactly two columns cut at such a gap are not
  columns when one of them has a line at least 12 em wide (running text) and the other holds a single line, or lines that are not
  neighbours (the first column's lines in between stop before the gap) and are at most a third of the region's lines (at least three):
  that column is the end of lines of a paragraph, and the region is cut at its empty bands as if it had no column gutter.
- **Lists in columns.** The items of a list that the page sets in columns (a cast list, terms with their translations) come in the page's
  source order, which runs down the first column and then the next. A region whose columns have evenly spaced left edges (pitch within 10%
  of the first), items of one left edge (within 0.75 em), at least three lines each, items at most 60% of the pitch wide, similar median
  item widths (within 1.7), and at most 30% numbers, is read column by column, never row by row, and is not rebuilt as a table later
  (`table-structure-v1.md`). Rows of such a list that the horizontal cut separated into one band per row are put back into the columns
  they came from when three or more consecutive bands share the same left edges.
- **Infobox.** Two columns, the right one narrower (15% to 40% of their width) with at least 8 lines and starting within six text heights
  of the first line of the body (at least 5 lines, longer than the box is wide), are read box first. In the page's source order, and in
  the narrow layout of the same page, a box that floats beside the text comes before it.

### Hanging-indent clause labels

A clause label set in the margin (`(a)`, `1.2`, `§ 4`, a bullet) with the clause text indented past it would be cut as two columns: every
label read before any text. After the table test, a region is read as clauses instead when its left column holds only labels (at most
2 words and 10 characters each, at least 2 of them), each with text on its own row, and at least 70% of the right column's lines
start within one line height of one left edge (a hanging indent). Each label is then read with its first line and the lines wrapped
under it, clause by clause. A table, a form or a menu with short entries fails the test (its right column is not one left edge) and
keeps the ordinary cut.

### Paragraphs

The page reader cuts blocks at empty bands of half a text height. A block that is a left-aligned run of text (60% of its lines start
within 0.4 line heights of one margin; fewer than 25% of its lines in several cells; no rotated lines) is split into paragraphs at a
line that follows (after Bringhurst, *The Elements of Typographic Style*, 2.3 and 2.4):

- a gap: the line pitch is above 1.2 times the block's median pitch and above it by at least 0.22 line heights;
- a first-line indent: the line starts 0.9 to 4 line heights right of the margin and the previous line is not itself indented;
- a short line: the previous line stops short enough for the next line's first word to have fitted, by 0.6 line heights more, while
  the next line reaches within 10% of the measure of the full right edge.

A list-marker line never starts a split on its own, tables and standalone blocks are left whole, and a block with no break is
unchanged, so existing pages keep their blocks.

### Running headers and footers

A page read from pixels gets the header or footer role on blocks of one or two lines (at most 120 characters), as follows
(`OcrOptions.MarkHeadersAndFooters`, default on):

- **Within one page:** the block lies in the top or bottom 7.5% of the page, is set off from the other text by at least one line
  height, its lines are at most 1.15 times as tall as the body's, and the page has at least 6 other lines. A heading is larger than
  the body and a receipt or screen has no body to be set off from, so neither is marked.
- **Across the pages of one call:** a block in the outer 12% whose text is equal on at least 40% of the pages (and at least two)
  once every digit run is folded to one mark (so `Page 3 of 9` and `Page 4 of 9` are one text), standing within 2% of the page height
  vertically and 3% of the page width at an edge or the centre.

Pages read from a PDF text layer keep the roles the layer gave. Markdown drops these blocks as it drops text-layer furniture.

### Offsets into text

`OcrLine.GetWordSpans()`, `OcrPage.GetWordSpans(layout)` and `OcrPage.GetLineSpans(layout)` give each word's and line's start and
length, in UTF-16 code units, in the page's text (`Paragraphs`, the text member of the JSON) or its lines text. They are
derived from the model, not stored: the JSON gains no member, so documents stay byte-identical. A line's text is its words joined by one space,
with a tab where a new cell starts; a word that the text of a hand-built line does not contain has span (-1, 0).

## Word segmentation

The recognizer emits a space class where it believes there is a gap, and it is wrong in both directions: it cuts words
(`immedi ately`, `$40, 181.65`, `2014- 02-15.`) where the ink is continuous, and it fuses words (`Iagree`) across an empty stretch.
After a line is read and before its words get boxes, the reader re-decides the spaces from the line image. Only spaces change:
every character, its probability and its extent stay as the network gave them, so numbers, amounts, dates and addresses keep
exactly the characters that were read. A word whose characters do not change keeps its edges and confidence; a word made by
joining or cutting gets text from the characters, edges halfway across the neighbouring gaps (the line's ends where the network
first and last fired), and a raw confidence that is the mean of its characters' probabilities (calibrated as any word).

**Evidence.** The scaled line image (the recognizer's input, 32 rows) gives the ink columns: the line's background is the median
pixel value; `top` is the 99.5th percentile of the distance from it; a pixel is ink when its distance exceeds `(top + 1) / 2`, and
a column is ink when any pixel in it is. A line whose `top` is under `MinContrast` (64) is left as read. An *empty stretch* is a
maximal run of non-ink columns with ink on both sides (the margins are not stretches). A stretch belongs to a pair of neighbouring
characters when it touches the span between the two characters' centres (a character's run of steps is not always inside its
glyph); `widest[p]` is the widest stretch touching pair `p`.

**Taking a space out.** A space the network emitted after character `p` is removed when `widest[p]` is small and one of:

1. *Number or date* (`widest[p] <= NumberGap` = 6): the two words are the halves of one number. The left word ends in a number
   (its longest suffix of digits, `,` `.` `/` `:` `-`, from its first digit) and the right word begins with a digit or a date
   separator, and either (a) the left number ends in `,` after `1-3 digits (,3 digits)*` and the right word begins with exactly
   three digits (`$40,` `181.65`); (b) the left number's last comma group has one or two digits and the right word begins with
   exactly the digits that complete three (`16,0` `80.65`); (c) the left number is only digits and `/ - : .` with at least two
   digits and ends in `/` or `-`, and the right word begins with a digit (`2014-` `02-15.`); (d) the left number holds a `/` or
   `-` and the right word begins with `/` or `-` followed by a digit (`24/07` `/2010.`).
2. *Letters* (only when the engine has a word model): the left word ends and the right word begins with a letter; with their
   outer non-letters set aside, neither piece has an upper-case letter other than the first letter of the left piece (capitals
   inside mark codes, abbreviations and headings, which the model cannot judge); when the line has at least `MinSpacesForGap` (4)
   network spaces, `widest[p]` is at most `ModelRatio` (0.7) times the median stretch at those spaces; with `Score` the word
   score of the character model below, `gain = Score(joined) - (Score(left) + Score(right))`, and the space goes when either
   - `widest[p] <= ModelGap` (5) and `gain >= ModelMargin` (2.0 nats): plain evidence; or
   - `widest[p] <= ModelGapWeak` (6) and `gain >= ModelMarginWeak` (1.0 nat) and the lower of `Score(left)` and `Score(right)` is at
     most `WeakPieceMax` (-2.0): weak evidence, enough when one piece is clearly no word (`Janu` + `ary`, `Fieldn` + `ote`). A
     piece that is a rare real word (`tax` scores about -1.7) is not bad enough, and neither are two pieces that both score as
     words: they need the plain evidence.

   A piece the model has no score for (digits, code symbols, letters outside the script) never joins: the code-word rule.
3. *Word frequencies* (only when the engine has a word frequency table, `word-lm-v1.md`): the same piece rules as 2 (letters at
   the cut, outer marks set aside, no capital inside a piece other than the first letter of the left piece) and, in addition, no
   digit and no code symbol (`@ # _ / \ = % + * ~ ^ | < > [ ] { }`) anywhere in either word, the marks around the letters
   included. Both pieces are lowercased by the table's folding, and `a`, `b` and `ab` are looked up (`q` is the stored quarter-bits
   of a count; a missing word has `q_missing`). The space goes when `widest[p] <= FrequencyGap` (9), the stretch is at most
   `FrequencyRatio` (0.85) times the line's median word gap (on lines with at least `MinSpacesForGap` network spaces), `ab` is in
   the table with `q(ab) >= FrequencyMinQuarter` (10), and

       q(ab) + q_total - q(a) - q(b)  >=  FrequencyMargin (28) + 24 if a piece is one letter + 16 if both pieces have q >= 24

   The extras keep out pairs of real words that happen to make a word (`dare` `say`, `a` `gain`). Integer arithmetic only.

Word breaks the network left out are put in by two further rules, after the ink-gap rule above (which needs a stretch of `SplitGap`
(9) pixels and `SplitRatio` (3.5) times the line's letter gap):

- *Vertical bar, middle dot and bullet.* A separator mark (`|`, `·` or `•`) and the letter, digit or closing mark before it, or the
  letter, digit or opening mark after it, are cut when the stretch between them is at least `BarGap` (5) pixels and at least
  `BarExtra` (2) more than the line's median letter gap (`Genealogy|` `Search`, `Alvarez·` `Oct`). The same address-word guard
  as for the ink-gap rule applies. Two separator marks in a row stay together.
- *Fused capital I.* A network word that is a capital `I` followed by two or more lower-case ASCII letters is cut after the `I`
  when the stretch is at least `FusedIGap` (4) pixels and `FusedIExtra` (2) more than the line's letter gap, the rest is in the
  word frequency table with `q >= FusedIWordQuarter` (20; `agree` has 23) and the whole word, lower-cased, is not in the table with
  `q >= FrequencyMinQuarter` (10) (`Iagree` → `I agree`; `Index` and `Ian` are words and stay). It needs a word frequency table.
4. *Addresses, web addresses and amounts* (`widest[p] <= CodeGap` = 6 and, on lines with at least `MinSpacesForGap` network spaces,
   at most `FrequencyRatio` times the median word gap): none of these has a space in it, so a break goes where the two words are
   the halves of one. Only the text of the two words is judged (no word model or table is needed), by the first rule that applies:
   (a) the right word is `@` followed by a domain with a point inside it, and the left word is made of letters, digits and
   `. _ % + -`, ending in a letter or digit (`elena.nair` `@example.com`); (b) the left word holds `@` with a point after it and ends
   in a letter and a full stop, and the right word is two or more lower-case letters, a closing mark allowed after them
   (`dad@corp.example.` `net`); (c) the left word is made of letters, digits, points and hyphens, is longer than two characters,
   and ends in a full stop after a letter or digit, and the right word (a closing mark allowed after it) is one of `com gov org net
   edu io uk mil info biz app dev example`, all lower-case or all upper-case (`IRS.` `gov`; a sentence would continue with a
   capital; `us` and `co` are left out because they are words); (d) the left word is letters and `:`, and the right word starts with
   `//` (`https:` `//irs.gov`); (e) the left word holds `//` or starts with `www.`, ends in `/`, and the right word starts with a
   letter or digit; (f) the left word ends in `$`, `£` or `€` that no digit precedes, and the right word starts with two digits, or a digit
   and a point or comma (`$` `17,906.36`; a lone digit is not an amount). Characters never change: only the break is taken out.
5. *Contractions and possessives* (`widest[p] <= CodeGap` = 6): the left word ends in a letter and the right word is an apostrophe
   (`'` or `’`) followed by one of `s t d m ll re ve`, closing marks allowed after it (`brother` `'s`). Nothing else starts with
   an apostrophe and a bare ending, so no model is needed.
   Rules 1 to 5 are tried in that order and any one of them takes the space out.

**Putting a space in.** A stretch that no network space accounts for (no pair it touches has a network space) becomes a space at
the pair it overlaps most when its width is at least `max(SplitGap, SplitRatio x letterGap)` (`SplitGap` = 9 pixels,
`SplitRatio` = 3.5, `letterGap` the median `widest` over the line's pairs inside words, so letter-spaced print is not cut) and
the two characters may be separated: both sides are letters, digits or marks that can end or start a word (a closing mark `. , ; :
! ? ) ] } % ' " » …` and its quotes may end a word, a currency sign or an opening bracket or quote may start one),
not two digits, not a point or comma that follows a digit, and not inside a word that contains `@` or `//`.

**Word score.** `Score(letters)` (letters only) is the sum, over each letter and the word end, of the character model's
`LogProb(context, symbol) - MeanLogProb` floored at the decoder's floor (-1), with the case-folded symbols of the script that
covers the most of the word's letters (the first on ties; no score when it does not cover all of them) and the word start as the
first context symbol, as in `decoding.md`, in `double` in that order. A typical word scores about zero. The word model is the
model file that ships with the models package (`charlm-v1`); an engine without one skips rule 2 above and nothing else.

The frequency rule's parameters were chosen on the held-out tune sets (thirteen sets of generated and real-web pages) and checked on
five newly generated sets that were not looked at while choosing; no set got worse in CER, WER or reading order.

The first parameters were chosen on pages that are not part of the benchmark sets (a degraded-scan set and a screenshot set
rendered with new seeds). The weak-evidence values were chosen on the held-out tune sets, by counting joins that the truth text
confirms against joins of two real words over every candidate space the engine met there; the benchmark sets were counted in
the same tables as information and agree. `OcrOptions.FixWordSpacing = false` turns the whole step off. Pages from a PDF text layer or an LLM are not
re-segmented.

## Digits and the letter O

After word breaks are settled, the one step that changes a character: the recognizer reads `0` as `O` in identifiers and dates
(`ACC-71O3O5`, `2020-04-O7`), and the neighbours of the letter settle which it is. For each word:

1. A word with fewer than `MinDigits` (3) ASCII digits is left as read (`O2`, `No.7`, `COVID`).
2. The word is cut into runs of ASCII letters and digits (the pieces between punctuation). A run that holds only digits and the
   capital letter `O`, with at least one digit and at least one `O`, has each `O` replaced by `0`. A run with any other letter
   (`ACC`, `CO2`, `COVID19`) or without a digit (`OO`) is left alone, and so is a run that is not separated from letters by
   punctuation (`ACC71O3O5`).

Characters keep their extents and probabilities; the word keeps its confidence and box. Only the text of the word and of the
changed characters differ. The rule is deliberately narrow: over about 100,000 truth words of the benchmark and tune sets
(receipts included, with their many `0`s) it changes none, and on the engine's output it changes five words, all
corrections. It was written from the three `O`-for-`0` errors of two benchmark pages and checked on the held-out tune sets, which hold two more.
`OcrOptions.FixDigitLookalikes = false` turns it off. Beam decoding with the character model keeps words that contain digits
exactly as greedy decoding reads them (`decoding.md`, "code-word rule"); this step runs afterwards on either result, so the two
do not conflict: the code-word rule decides what the decoder may change, this step is a separate post-recognition fix. The reverse
(`l` or `I` for `1`) is not handled: the sets hold no such error.

## Separators

The recognizer often reads the middle dot, the bullet and the vertical bar between menu items, breadcrumbs and bylines as a hyphen
or another small mark (`By Ana Costa - 3/2/2021 - 4 min read`). After word breaks are settled, each one-character word between two
other words of a line is judged again from the pixels of the scaled line image. Like the digit step, this changes characters only;
the word keeps its box, confidence and per-character extents, and nothing is added or removed. All arithmetic is on integers, so the
result is the same on every path and at every degree.

**Candidates.** A word of exactly one character, neither first nor last in its line, read as one of
`- – — . , ' * ° ~ _ : ; ^ + = ¨ ˙ ‧ ∙ ⋅ ● ○ ▪ ◦ ¤ º ª` or the grave accent (a dot),
`·` or `•` (a dot the network already decided), or `I l 1 ! ¦ / \ ( ) [ ]` (a bar). Other letters and digits are never candidates for a
dot, and a word of two or more characters (`-x`, `--`, `a-b`) is never touched, so hyphens and dashes inside words stay.
The first and the last word of a line (a list marker, a trailing mark) are candidates only when read as one of `º ª ° ˙ ‧ ∙ ⋅ ● ○ ▪ ◦ ¤`,
`·` or `•`, and only for the dot test below: a hyphen, a full stop, a letter or a bar mark there is left as read. A line needs at
least two words.

**The glyph.** Ink pixels are those the word segmenter uses (distance from the line's median grey above half the line's strongest
contrast; lines fainter than `MinContrast` are left as read). The glyph is the run of ink columns that contains the first ink column
of the word's extent, grown over every adjacent ink column, so an extent that cuts the glyph short does not matter. A run wider than
the line image is high is not a separator. In it, the largest 8-connected piece must hold at least 80% of the ink; its bounding box
is `w` by `h` with `area` ink pixels. The reference is the line's other ink columns, leaving out the columns of all candidates (a row
of bars is no reference for itself); at least 8 are needed. `L` is the median over them of the column's ink height (top to bottom
ink row), `mid2` the median of top + bottom, and `tallest` the largest ink height.

**A dot or bullet** (the candidate is not a bar mark) when all hold:

- `w` and `h` are at least 1; `45 <= 100 w / h <= 160`; or, for a blob at most 25% of `L` wide, `w <= 2 h`. A hyphen or dash the network read
  with confidence 0.8 or more needs `100 w / h <= 130`: a short hyphen and a dot look alike, and the network is usually right
  about a hyphen it is sure of.
- `area >= 0.55 w h`.
- The blob's centre (`2 * top + h - 1`, twice the row) is within 25% of `L` of `mid2`.
- The diameter `(w + h) / 2` is between 10% and 90% of `L`.

The result is `•` when the diameter is at least 38% of `L`, else `·`. A word the network read as `·` becomes `•` only from
45%; one read as `•` becomes `·` only up to 28%; otherwise the network's own mark stays.

**A bar** (`|`) when `w <= max(2, 0.15 h)`, `area >= 0.8 w h`, `h >= 1.12 *` the tallest other ink column and `h` is at least half the
line image's height. A capital `I` or a `1` is not as tall as a vertical bar, which reaches from above the ascenders to below the
baseline, and is thicker.

The constants are in `SeparatorGlyphs` and were set on held-out screenshot, layout and generated interface-text pages; they are
not tuned on the benchmark. `OcrOptions.FixSeparators = false` turns the step off.

## Dot leaders

Contents pages, lists of figures and forms join a title to a page number or a line number with a run of full stops. The recognizer
reads text, and a long run of dots in the middle of a line makes it lose the words in front of the run and invent letters. So a
line is searched for a leader from its pixels before it is read; a line with one is cut at the leader, its two parts are read apart,
and the leader is put back as words, the way a text layer has it.

**Finding.** In the line's ink box (8-connected components of the page's ink at the line's own threshold; more than 20,000 components
means the line is not searched; lines narrower than 3 line heights are not searched), components whose box covers 3 pixels or fewer
are grain and are left out (they stand between dots in a scan and must not end a run). A *dot* is a component 2 pixels or more on
each side, at most 0.3 of the line height wide and high, with width/height between 0.5 and 2, in the lower half of the box.
Neighbouring dots in left-to-right order form a run while each has the first dot's baseline (within max(2 px, 0.3 of its size)) and
size (ratio 0.6 to 1.7) and sits one pitch from the last, within 30% of the run's pitch (the second dot: 1.3 dot widths to 2 line
heights). A pair of dots that does not grow into a run of at least 3 uses up neither of its dots: the next candidate
starts at the second one (a full stop and the first dot of a leader pair up under the wide limit, and the leader must still start at
its first dot). A gap of two or three pitches between two runs of the same pitch is a dot too faint to see, and the runs join. A leader has
at least 6 dots, 6 of them seen, a pitch of at most 2 line heights (stops set half an em apart are about 1.5 line heights apart when
the box holds no descenders) and at least 1.3 mean dot widths. When its first dot touches the ink in front of it (less than half a
pitch away), that dot is the sentence's full stop and is not counted. A run that reaches the right edge of the box continues: the
search window grows by 4 line heights until the run ends inside it, bounded by the page width. The ink left of the run and the ink
right of it (up to the first gap wider than 1.5 line heights) become the boxes of the two parts. Only upright lines of the ordinary
finder are searched; tilted lines and lines recovered from faint text are read as before.

Two checks keep small text from being taken for a leader. Other components in the box are *strays* when they are no bigger than 1.5
times the dots (plus a pixel) and stand on their baseline, and *letters* otherwise; components of other runs of dots count as
neither. A run with more strays than max(2, a quarter of its dots) is a few letters of a line of text set as small as dots, and is
not a leader. A box shorter than 0.6 line heights is taken to hold the leader alone (the detector cut it into a strip of its own);
it may hold at most max(4, a third of the dots) letters.

**Faint leaders.** On a page whose typical line is at most 48 pixels high (up to about 200 to 250 dots per inch), the dots of a
leader are one or two pixels wide and blur takes their middle below the page's threshold, so the search above does not see them;
and the detector, which looks at a shrunk page, often boxes the text up to the dots and not the dots. For each upright line in which
the search found nothing, the search is made again over the line's box and 16 line heights past its right end, with the threshold
halfway from the page's threshold to the paper, but not past the left edge of the next strip on the same row (a strip lying mostly
right of the line's middle and sharing more than half of the smaller height), which is read on its own. The rules for a leader are
the same. The line's own box up to the first dot is the left part. Pages with taller lines do not make this second search.

**Reading.** The crop of each part has the columns of the leader (and of the other part) painted with the crop's median grey before it
is scaled. Detector strips that lie inside an extended leader are not read again. Pages and lines without a leader take the old path and
are byte-identical.

**Words.** The leader is one word of as many full stops as the run has dots, with the confidence 0.995 (counted from pixels, no network
read it) and a box around the run. If the page number starts within 2.5 pitches of the run, it is part of the same word
(`.........12`, as the text layer of a typeset contents page is). Full stops read right of the run are dropped. A run whose pitch is at
least 0.37 of the line height is *spaced* (`. . . .`: a full stop and a space advance about half an em, a full stop alone about a quarter
of one): each dot is a word of its own, and the number stays a word of its own. Words from the two parts are joined in reading order.

The constants were set on generated contents pages, lists of figures and tables in training-pool fonts, in both styles, at 300 dots
per inch and again reduced to 150 and 200 with blur and JPEG. The step reads pixels only and adds no parser.

## Noise filter

Before lines are arranged, the reader drops detections that are noise read as text: specks, scan grain and edges that were cut as
tiny lines and read as a few unsure characters, and lone dots and ticks. Two rules work on the recognized strips (one strip is
one detected line, its height is the height of its ink box).

*Small unsure words:*

1. A strip is a reference line when the mean calibrated confidence of its words is at least `AnchorConfidence`. The reference
   height is the median ink height of the reference lines. With fewer than `MinAnchorLines` reference lines the page is left
   alone: there is no text to be small against.
2. A strip is small when its height is under `min(RelativeHeight x reference, MaxHeight)` pixels. Small is relative to the
   page's own text, so a page set entirely in small type keeps everything; the pixel limit keeps proportionally small text on
   high-resolution pages.
3. In a small strip every word whose calibrated confidence is under `MaxConfidence` is dropped. In a tiny strip (height under
   `min(RelativeHeight x reference, TinyHeight)`: specks and grain a few pixels high) the bar is `TinyConfidence` instead,
   because such strips hold no real text but the recognizer reads a lone punctuation mark in them with middling confidence. A strip
   left with no words is dropped. Words in other strips are never touched by this rule, whatever their confidence.

4. **Small numbers.** A word made only of digits and the marks that join them (`. , : / - + ( ) %` and currency signs) with at least
   `SmallNumberDigits` (2) digits is kept in a small or tiny strip whatever its confidence, but only on a page where at least
   `SmallNumberPageMin` (3) such words would otherwise be dropped. On a photographed statement the amounts and dates are printed
   small and read with little confidence; measured on generated phone pages every such word the rule keeps lies on a printed word,
   and grain makes one or two number-like readings at most (a single stray run of digits is still dropped). Measured on 120 generated
   phone pages: amounts in a small strip that came back empty fell from 51 to 6, and the other development sets are unchanged.

*Small marks on a page with other scripts.* When the page has strips read by a recognizer for a script beyond Latin, Greek and Cyrillic, the rules above see only the Latin strips, and the pixel limit of rule 2 does not suit large type (a page of Arabic at 300 dpi has lines 60 px tall, and the dots and hamza the detector cuts from them are 20 to 40 px). One more rule runs first on every strip of the page: the reference height is the median thickness (height; width for a vertical strip) of the strips whose mean confidence is at least `AnchorConfidence` (at least `MinAnchorLines` of them), and in a strip thinner than `RelativeHeight x reference`, with no pixel limit, every word under `MaxConfidence` is dropped. Latin-only pages never run it.

*Shape rules on a page with other scripts.* In strips of horizontal text read for a script beyond Latin, Greek and Cyrillic, a word of one or two characters is also judged by its box against the same reference height (at least `MinAnchorLines` strips of three or more characters). It is dropped, whatever its confidence, when it is narrower than `SliverWidth` (0.2) of the reference and at least `SliverHeight` (0.45) tall (a table rule's edge or a stem read as a character), or shorter than `SpeckHeight` (0.25) and narrower than `SpeckWidth` (0.4) (a dot or a piece of a glyph). Never dropped by these: marks alone, thin stems (`1 l I |`, alef, waw, dal, reh, zain, Hebrew vav, danda, Hangul ㅣ) and thin ideographs or kana (only the speck rule applies to them). Two refinements: a word of Hebrew or Arabic-script letters narrower than `ThinWidth` (0.1) of the reference and at least `ThinHeight` (0.3) tall is a hairline and goes too; and a word that is only ideographs, kana, Hangul and their stops, read with confidence of at least 0.9, in a strip of at least three characters where another word lies within one reference height, is a glyph of that line and stays whatever its box. The box of a word is the ink inside the stretch the recognizer aligned to it, and the last block of a line of square characters can come out as a stem or the foot of its strokes (`이` as `ㅣ`, `人` as one leg) when the stretch ends early.

*Dots and ticks* (after the first rule, in strips of any height): a word made only of the characters . , : ; ' " ` ´ ‘ ’ “ ” (a
speck read as a mark) is dropped when its calibrated confidence is under `SpeckConfidence`, but only on a page that has at least
`SpeckPageMin` such words: dust comes in numbers, while a clean page has none or a stray one, and the stray one may be a real mark.
Dashes, bullets, middle dots and other separators are words of their own on real pages and are never dropped by this rule.

*Controls* (any strip height): radio buttons and checkboxes are drawn rings and squares that the detector finds as lines of their
own and the recognizer reads as a letter or a letter and a bracket. A word whose text is one character from
`O Q L D C E Г [ ]`, such a character followed by one from `] ) [ l I |`, or such a character followed by one of `l I | 1` and a
closing bracket `] )` (a box with a stroke inside, read as `Dl]`), is dropped when its calibrated confidence is under
`ControlConfidence` and it is alone in its strip, or first or last in it with a gap to its neighbour of at least half its own
height (a control sits apart from its label; a letter in running text is a word space away). A word that ends in a closing bracket
is shaped like nothing else on a page, so it needs only `ControlBracketGap` of its height (a checkbox's label often starts closer
than half a height). A letter read with confidence (a grade, a column label) stays, as does any word with a letter outside this
set (`Do`, `OK`) and a digit.

*Strokes* and *contained fragments* below apply only on a clean page: one where at least `CleanPageShare` of the characters are in
words read with a calibrated confidence of 0.9 or more. On a photo of a receipt or a noisy scan thin real characters (`1`, `I`,
`T`) are read with little confidence as well, and dropping them costs recall.

*Strokes* (any strip height): a table rule's edge, a letter's stem or a line at the page edge is cut by the detector as a thin line
of its own, and the recognizer reads it as one narrow character (`1`, `I`, `l`, `]`) with the lowest confidence it gives. A word of
one letter, digit or bracket (`[ ] ( ) |`) is dropped when its calibrated confidence is under `StrokeConfidence` and its box is at
most `StrokeAspect` times as wide as it is high. Dashes, dots and bullets are not strokes. A real narrow character (a lone `I` or
`1`) is read with confidence and stays.

*Contained fragments* (any strip height): when a word of at most `ContainedMaxLength` characters has at least `ContainedFraction`
of its box area inside the box of a word with more characters, it is the same ink read twice (the detector cut a stem or a letter of
the word as a line of its own: `p` over `perfect`, `(` over `(with`). Two printed words never share a box like that, so the short
word is dropped, whatever its confidence. Candidates are found through a grid with 128-pixel cells, so a page costs one pass.

*Repeats* (any strip height, any page): when a word has at least `RepeatFraction` of its box area inside the box of another word, has at
least two letters, digits or combining marks (Unicode categories Mn and Mc: the vowel signs of Indic scripts belong to the word, so `है` is two
of them; case-folded, punctuation left out), and those are a contiguous run of the other word's, it is the
same ink read again (the detector boxed a stretch of a line a second time, so `firea` and `ms.` appear over `firearms.`, or a second `in`
over `in`). The repeat is dropped; of two readings with equal letters the less confident goes (the later one when equally confident). A
misread repeat (`arn` for `arm`) is not a run of the word's letters and stays. Same grid as above. Unlike the two rules above it does not
wait for a clean page: it needs a shared box and shared letters, which two printed words never have. On a page with lines read for other
scripts, which the other rules in this section are not shown, this rule alone runs over every strip.

The parameters are `MaxConfidence` = 0.5, `RelativeHeight` = 0.6, `MaxHeight` = 12 px, `TinyHeight` = 8 px, `TinyConfidence` = 0.99,
`AnchorConfidence` = 0.9, `MinAnchorLines` = 3, `SpeckConfidence` = 0.9, `SpeckPageMin` = 3, `ControlConfidence` = 0.9,
`ControlBracketGap` = 0.2, `StrokeConfidence` = 0.2, `StrokeAspect` = 0.5, `ContainedFraction` = 0.6, `ContainedMaxLength` = 1, `RepeatFraction` = 0.6, `CleanPageShare` = 0.95. The control rule's glyph set and bar were read off the unmatched words of two benchmark sets (form and
dialog screenshots, form pages) and then checked on held-out screenshot and layout sets rendered with other seeds, where the same
glyphs appear. The other values were chosen on pages that are
not part of the benchmark sets: a degraded-scan set and a screenshot set rendered with new seeds, and the validation split of the
generated page set. The dropped words never reach reading order, tables, `text` or the JSON; the page gets one diagnostic stating
how many words were dropped. The stroke and contained-fragment rules and the bracket gap were found on the unmatched words of held-out layout and screenshot
sets (pages rendered with other seeds than the benchmark sets), where most of the extra words on a clean page are these three kinds.
Together the new rules removed 80 words from the four held-out and two benchmark synthetic layout and screenshot sets, all of them
extra or wrong; 108 from real-PDF pages, 11 of them right (form `X` marks and a capital letter); and 36 from degraded, phone and
receipt pages, none right. Three values were set after reading dropped words on benchmark development pages, not on held-out sets:
the confidence bound of 0.2 and the clean-page gate (the first version lost recall on receipt photos), and the one-character limit
of the contained-fragment rule (two-letter words such as `If` and `be` were dropped on real forms). `OcrOptions.DropNoise = false` turns the filter off. Pages from a PDF text layer or an LLM are not
filtered.

**Strips read by a family recognizer** (a recognizer whose scripts do not include Latin) skip rules 1–4, which know Latin spelling and letter sizes. They have one rule of their own, applied before the others, on every page: a strip is dropped when (a) it holds no letter or digit and no word of it has confidence 0.9 or more, or (b) it holds at most two characters and no word has confidence 0.5 or more. A recognizer must read every speck as something, and on scans the specks come out as isolated marks and single glyphs at low confidence; real lines of these scripts have letters, more than two characters, or are read with confidence. Pages read with Latin recognizers only are not touched.


## Stray accents

On a badly scanned page a speck above or below a letter is read as part of it: the network writes `thé` for `the`, `dọwn` for
`down`, `budġet` for `budget`, usually with middling confidence. Right after recognition, before the noise filter, a page-wide pass takes
such marks off. It changes characters, never boxes or confidences, and it is part of the noise cleanup
(`OcrOptions.FixStrayAccents`, default true, does nothing when `DropNoise` is false). It needs the word frequency table
(`word-lm-v1`); without one nothing changes.

*Page gate.* Count the words that hold a letter, and among them the words that hold a precomposed Latin letter with marks (a letter
whose canonical decomposition is an ASCII letter followed only by combining marks). When the second count exceeds `AccentPageShare`
of the first, the page is in a language that uses accents and nothing changes.

*Word rule.* A word changes when all of these hold:

1. Its calibrated confidence is under `AccentConfidence`.
2. Trimming characters that are neither letters nor digits from both ends leaves at least two characters, and every one of them is an
   ASCII letter or a precomposed Latin letter with marks. A digit, a hyphen or apostrophe inside, a letter of another script and a
   letter without a plain form (`ß`, `æ`, `œ`) leave the word as it is.
3. The lowercase word with its marks taken off is in the frequency table, and its count, in quarter-bits (four times the base-2
   logarithm), is at least `AccentMargin` above that of the lowercase accented spelling (a word the table lacks has the table's
   missing value). Eight times as frequent is `AccentMargin` = 12.

Each marked letter is replaced by its ASCII letter in the case it had; the word's characters (when kept) change the same way. The
page gets one diagnostic with the number of words changed. The decomposition comes from the pinned normalization tables
(`text-normalization-v1`), so the result does not depend on the platform's globalization settings. Values: `AccentConfidence` =
0.97, `AccentMargin` = 12, `AccentPageShare` = 0.12. They were fixed in advance and kept after trying margin 8, a bound of
0.99 and no page gate on three held-out degraded scan sets, where the choice moved the word error by under 0.02 points. The
page gate never fires on the degraded sets used, so its value is a precaution for accented languages and was not tuned.

## Non-square pixels

A capture can declare different resolutions across and down the page: a standard-mode fax is 200 by 100 dots per inch, so every pixel is twice
as tall as it is wide. The detector and the recognizer were trained on square pixels, and a page read as it is arrives squashed to half its
height: on standard-mode fax pages about half of the amounts were misread, against about 1% on fine-mode (200 by 200) pages of the same documents.

The resolutions come from the file (`OcrPages` with a path, stream or bytes) or from `OcrOptions.Dpi` and `OcrOptions.VerticalDpi`. Let
`k = dpi / verticalDpi` (`VerticalDpi` null means the same as `Dpi`; without `Dpi` nothing is known and nothing is done):

1. `|k - 1| <= 0.05`: read as it is (scanners declare 300 by 298). `k` beyond 4 or below 1/4 is a bad header: read as it is, with note
   `OCR113`. A stretched page above `MaxImagePixels` is also read as it is, with `OCR113`.
2. `k > 1`: the page is resampled to `width` by `round(height * k)` pixels (ties to even); `k < 1`: to `round(width / k)` by `height`. The
   filter is OneImage's `Auto` (Catmull-Rom on the axis that grows), in gamma space like the detector's own resize. Note `OCR112` says so.
3. A stretched page whose pixels are at least 99% pure (below 8 or above 247) in the *source* is a 1-bit capture. The cubic overshoots at
   its hard edges, so the stretched page is smoothed: two passes of the binomial filter `[1 2 1] / 4`, each pass across the rows and then
   down the columns, in integers, each division rounding half up (`(a + 2b + c + 2) >> 2`), the outermost pixels repeating. No other page is
   smoothed, and 1-bit pages with square pixels are not touched.
4. The stretched page is read like any page (turn, deskew, detector, recognizer, angle search). Every box and quad is then scaled back by
   `width / stretchedWidth` and `height / stretchedHeight`, so coordinates are in the pixels of the image given. `skew` is mapped by
   `atan(tan(skew) * fy / fx)`, computed with fixed-order series (`tan`, and `atan` through `2 atan(t / (1 + sqrt(1 + t^2)))`), not the
   platform's math library.
5. `width` and `height` stay those of the image; `unitsPerInch` is the horizontal resolution and `unitsPerInchY` the vertical one. The
   searchable-PDF writer sizes the PDF page with both, so the page has the right shape on paper.

A page with square pixels takes none of these steps and costs nothing.

Measured on generated financial pages the reader had not been tuned on (80 fax, 80 scan and 80 table pages), money, date and account values
not read exactly, standard-mode fax: 49.8% as read before, 15.5% after the stretch, 10.9% after the stretch with two smoothing passes (one
pass 12.2%, three 10.6%). Fine-mode fax is not smoothed because it is not stretched: smoothing every 1-bit page raised its misses from 1.3% to
1.5%. Resolution alone is not the cause of the low-DPI misses: stretching every page below 270 dpi to 300 dpi changed scans by under 0.1
point (200-dpi scans stay at 9.5%), so there is no scale step.

## Scripts

A page can be read by several recognizers: the Latin, Greek and Cyrillic one and any number of **family** recognizers (CJK, Arabic, Hebrew,
Indic ...) whose container lists their `scripts` (`model-container-v1.md`). An engine with only the first one reads and routes exactly as
before; nothing in this section applies to it, and its pages carry no `script` member.

**Routing.** `OcrOptions.Languages` (BCP 47 tags, validated as tags; null or empty means no restriction) names the scripts a call reads: each tag maps
to its scripts (`ja` Hani, Hira, Kana; `zh` Hani; `ko` Hang, Hani; `ar`, `fa`, `ur` Arab; `he` Hebr; `hi` Deva; ... and `en`, `fr` ... Latn; a tag with
an explicit script subtag such as `sr-Latn` uses it). Only recognizers that cover one of those scripts read the page. A tag no installed recognizer covers
gives a warning (`OCR114`). Per line, an optional script identifier (`IScriptIdentifier`, given the line's pixels) decides the script when its
confidence is at least 0.5; otherwise the allowed recognizers read the line in install order (the Latin-family one first) and the reading with the
highest calibrated confidence (words weighted by length) wins, a recognizer after the first being tried only while the best so far is below 0.95. A family recognizer (one that does not read Latin) takes a line from a recognizer that already read it only when its reading holds a character of its own scripts, so digits, bullets and Latin words that a wide model reads with a little more confidence stay with the Latin recognizer.
With an identifier and more than one recognizer, the page decides first. One identification-only pass over the page's lines (nothing is read) casts a vote: each line adds its width times the identifier's confidence to the script it names. The page is a page of other scripts when lines named in a script beyond Latin, Greek and Cyrillic hold at least 30% of the weight (on the 1,590 generated non-Latin pages the share was at least 0.388; on Latin pages with every family installed it was at most 0.15). **Mixed pages.** A page where other scripts hold under 30% of the weight is also a page of other scripts when at least one of its lines is *confirmed*: the identifier named it a script beyond Latin, Greek and Cyrillic with confidence 0.9 or more, the recognizer for that script reads the same crop with calibrated confidence 0.5 or more and as substantial text of its scripts (at least three of its letters, and at least half of all the letters of the reading: a lone comma or mark read from a speck does not count), and the Latin recognizer reads the crop with calibrated confidence under 0.5 (characters of another script come out of it as unsure noise, while a Latin line the identifier misnamed reads well). The confirmation reads only those lines, so it costs nothing on a page where the identifier names none. This keeps a Chinese page with an English abstract, an English page with a Chinese table or a bilingual form from being read as Latin by the vote alone. A page the vote calls Latin is read exactly as it is with only the Latin recognizer installed: no other recognizer reads it and the page rules for other scripts (columns of vertical text, joined line pieces, marks around lines, the noise rule for family strips) do not run. On a page of other scripts, a line named in a script beyond Latin, Greek and Cyrillic with confidence 0.9 goes to the recognizer for that script; every other line competes between the installed recognizers, except that the Hebrew recognizer takes part only when Hebrew-script lines hold at least 10% of the vote weight (it reads the grain of a scanned Japanese page as letters with high confidence: 8.28 → 3.89 CER on the generated Japanese scans with all four families installed; Arabic and Indic recognizers taking unsure strips helps, because the noise rule then drops them). When the call gives `Languages`, they replace the vote: tags that no installed non-Latin recognizer reads give the Latin path, any other tag gives the routing above. Without an identifier a family recognizer takes a line only when its reading holds a character of its own scripts.

The models package carries the identifier (`script-id-v1`), and an engine that gets a recognizer for another script has it by default, so the vote above is the normal path. An engine without one (the identifier turned off, or a custom engine) reads **Latin first**: when the call gives no `Languages`, the page is read as an engine with only the Latin recognizer reads it (angle search off for this look). If at least 0.9 of its characters lie in words of calibrated confidence 0.9 or more, that reading is the page, byte for byte what the engine without the other recognizers gives, and no other recognizer runs. Otherwise (including a page it reads as nothing, as vertical columns) the page is read with every allowed recognizer competing as described. On the 1,590 generated pages in non-Latin scripts the Latin reading's confident share was at most 0.71 (Japanese scans), so none passes.

A half turn the Latin recognizer asks for in the classical orientation decision is overruled when another installed recognizer reads the page's sample lines upright with more confidence than the Latin recognizer reads them turned: the Latin recognizer reads text in a script it does not know as confident noise either way up.
A line whose script no allowed recognizer covers is left unread and counted in one `OCR114` warning naming the script; a vertical line with
no vertical-capable recognizer gives `OCR115`. A line is never read by a recognizer that does not know its script. On a page of other scripts
the identifier does not have to be sure for this: a line it names, with probability 0.5 or more, in a script that no allowed recognizer reads is left
unread (a recognizer that reads another script would give it as noise); a line it is less sure of competes between the installed recognizers as above.

**No recognizer for other scripts installed.** The identifier is in the models package whether or not a family is installed, so an engine with only the
Latin-family recognizer (and a detector, and no `Languages`) uses it, but only where it can matter: a page the Latin recognizer reads with
confidence (at least 0.9 of its characters in words of calibrated confidence 0.9 or more, the share under which the angle search would start) is
that reading, with no identifier run, no extra time and the same bytes as before. For a weaker reading the page vote above is taken (one
identification-only pass; the detector's look at the page is reused). If lines named in other scripts with probability 0.9 or more hold at least 60% of the weight
(`MissingShare`; lines the identifier is only half sure of do not count here, because on short or odd Latin lines it names Arabic or Hebrew with moderate probability: pages of
Arabic, Hebrew, Japanese, Korean and Persian text measured 0.83 to 1.0, poorly read Latin pictures 0 to 0.37), the page is read again as a
page of other scripts with the rule above, so its lines in scripts nobody reads are left unread with `OCR114` (a column of vertical text:
`OCR115`) instead of coming out of the Latin recognizer as noise, and the angle search, which could only turn that noise, does not run. If those
lines hold from 15% (`MissingFloor`) up to 60%, the page is first given the angle search, and is read again with its lines unread only if the
search finds no better angle. Otherwise the reading stands and the angle search runs as it always did. A call with `Languages` keeps the rule for languages (above).

The same check runs on an engine that has some other recognizers and the identifier, for the scripts it still lacks, but only on a weak page whose reading
holds nothing outside Latin, Greek and Cyrillic (a page that a family already read in its scripts is left as it was). On any weak page the orientation decision
turned (it rests on a Latin reading, so it can stand a page of another script on its head) the page as it was given is voted as well, and when that vote says
other scripts the page is read from the given orientation with the rule above.
Known limit: with only the CJK family installed, a Hebrew page can be read as Han characters, which the check above does not look at; install the Hebrew family.

**`script` on words.** A word read by a family recognizer carries the ISO 15924 code of its dominant script (see the container spec for the rule);
words of the Latin-family recognizer carry none. It is written only when set and read leniently (absent means unknown or Latin).

**Word unit for unspaced scripts.** A word ends at a space class of the recognizer's charset. For characters of a script written without spaces
(Han, Hiragana, Katakana, Thai), a word also ends where the empty stretch between two characters is wider than 0.6 em, em being
2/3 of the line crop height: this is the bound OnePDF uses to cut such text layers into words, so a Chinese line is one word per phrase set apart
by gaps rather than one word per line or per character, and the text of a line has no space between the characters of a phrase. Hangul and every
other script are spaced. Where a line mixes scripts (`中文 abc`), the same rule applies to the boundary of each pair.
The stretch is measured from where the network fired, not from ink: a character is read at a step or two near its middle with blanks on both
sides, so the distance from one run to the next is about a glyph wide even when the glyphs touch. The stretch between two neighbours is the distance between
their run centres (first step plus last step plus one, halved, times the step width in pixels of the crop) less half the width of each glyph, which
is 1 em for ideographs, kana, Hangul syllables and the CJK and full-width marks (U+3000–U+303F, U+FF00–U+FF60, U+FFE0–U+FFE6) and 0.5 em for every
other character. A line's first character is read at the first step whatever its place in the crop, so its pair with the second is never cut by
a gap. The page stage (noise rules, line cells, columns) works on the short pieces the network's runs give, cut wherever the run-to-run distance exceeds
the bound as before; each piece records whether a word break lies before it, and when the page is finished the pieces with no break between them are put
together into one word (text joined, box united, characters concatenated, confidence the mean weighted by length), with `Cells` and the word indices of
tables and key-value pairs carried over; a cell start is never merged across. (Cutting by the empty steps between runs, as this section first said, gave one word per character: the run-to-run distance of touching
full-width glyphs is about 7 steps of 4 px against a bound of 0.6 em, 19 px at the 48 px input height.)

**Logical order.** A family recognizer's characters are in print order, left to right across the crop. For a line with right-to-left letters the
words are put in logical order with UAX #9 (rules X1-L2 over the line's characters, direction chosen by the majority of strong letters, paired
brackets mirrored, digits and Latin runs kept in reading order as embedded left-to-right runs); each word's box, quad and characters stay on the ink
they came from, and `Chars` are kept only when the word's character order did not change. The line is `direction: "rtl"` when its paragraph direction is
right to left. Text, Markdown and JSON hold logical order everywhere. A word's text is never in print order.

**Vertical lines.** A detector may mark a line as vertical (a column). It is cut as the column turned a quarter turn counter-clockwise (the top of the
page goes left), which makes it a horizontal line starting at the left whose crop is read like any other; its quad is that frame mapped back to the
page: P0 at the top of the column's right edge, P1 at the bottom of the right edge, P2 at the bottom of the left edge, P3 at the top of the left edge,
text running P0 to P1. `vertical` is true on such lines, `direction` is "ltr" (text runs top to bottom).

**Reading order with right-to-left and vertical lines.** The ordinary analysis (see Reading order) reads left to right and top to bottom, so a page
that has such lines is put into that frame and the result mapped back by index. On a page whose horizontal lines are mostly right to left, the page is
mirrored left to right: words, which are in logical order, then run left to right in the analysis frame and columns come out right to left, the way an
Arabic or Hebrew page is read. Vertical lines (columns read top to bottom, columns right to left) are turned a quarter turn counter-clockwise in the
analysis frame, which makes each column a line and puts the rightmost column at the top. Horizontal and vertical lines of one page are analysed
apart and their blocks merged by top edge, a horizontal block first on a tie. Tables are not inferred and paragraph splitting is not applied on pages
or lines of these kinds.

A page takes this treatment only when it has a vertical strip that read as text, or when more than half of its horizontal strips that have letters are
right to left (strips of numbers and signs have no direction and do not vote, so the table of a right-to-left page, mostly numbers, still mirrors).
In the analysis frame the horizontal lines get the table reading of any other page for tables without rules (including wrapped cells, below); a table's
columns are numbered from the left of the frame, which is the start of a right-to-left row, and its cell boxes are mapped back to the page. A strip that read as nothing (the remnant of a table rule, a speck), and a lone right-to-left strip on a page that otherwise reads left
to right (grain a recognizer of another script took for letters), do not decide it: such a page is arranged in the ordinary frame and reads its tables.

**Cells that wrap, in tables without rules.** On a page with lines read by a recognizer for other scripts, a table that no rules cut into bands reads the
lines of a wrapped cell with the row they belong to. A wrapped line sits between the baselines of the cells beside it, so the reading order sets it
apart from the table's rows, often as a block it takes for a form field. A line of such a block (any block that is not a table) joins the table when it lies
inside the table's width, in one of the table's columns (found as for any table, a line reaching several columns does not qualify) and within
2.5 median fragment heights of the table's vertical extent. It goes to the nearest row whose centre is at most 2.5 median fragment heights away. Lines that
are further from every row form rows of their own: lines that touch one another vertically (gap at most 0.3 of a fragment height) and lie in at least two
columns are the cells of a row all of whose cells wrap. A block joins only when every line of it qualifies, so a block with a line that fits no row
stays where the reading order put it. A row that took lines is read cell by cell, the cell's lines together, as a band between rules is
(table-structure-v1.md, cells of several lines), when it uses at least three columns and its lines are not aligned across them. Pages with no lines
read by such a recognizer read as before.

**Latin-only steps.** The word segmenter's joins and splits by frequency, separators from pixels, digit look-alikes, stray accents, the lone-digit and
sign recovery and the noise filter's rules are defined for Latin, Greek and Cyrillic text and are not applied to lines a family recognizer read.
Confidence reported for such a line uses the model's own curves.

## Segmented displays

A seven-segment or similar segmented display (an LCD or LED readout of digits, a few capitals, a decimal point, minus, colon and degree sign) is
read by its own recognizer, the **display recognizer**: a `crnn-v0` container whose `scripts` member is `["Qseg"]`. `Qseg` is a private-use code, not an ISO 15924
script: the characters a display shows are ordinary digits, Latin capitals and symbols, but its glyphs (separate segments, often with gaps inside a
digit) look nothing like print, so a line of it needs a model of its own. The script identifier names such a line with a class whose script label is `Qseg`.

- **Installed.** Three optional members of the models package: the display recognizer, a display detector (the page detector fine-tuned on displays) and a display
  identifier, a script identifier with a class labelled `Qseg`. `OcrEngine.LoadBundled` gives them to the engine when all three are embedded; `WithRecognizer` with a container
  that declares `Qseg` fills the recognizer slot and `WithDisplayDetector` the detector slot. The identifier that routes ordinary pages is not the display identifier and does
  not know the class. None of the three takes part in the ordinary reading of a page: a page the display look does not run on is read exactly as by an engine without them.
- **The display look.** Only a page that holds at most 40 words (a panel shows a few values; the columns of figures on a poor scan of a document look like a display to
  the identifier) and whose ordinary reading is either unsure (the weak-page test of the unread rule) or holds at most 12 words is given a look, and only when `ReadDisplays` is on and the
  engine has the display pieces. The second test is for a panel whose printed labels (`Date:`, `Temp:`) the ordinary reading is sure of while it finds none of the digits; a look on a page that
  empty can only add lines the identifier and the display recognizer both confirm. The look:
  1. detects lines with the display detector on the page and on the page centred in a canvas twice its size (the network always scales a page to the same long side, so
     the large digits of a display that fills a photograph are found only at the second scale); lines of the canvas pass that overlap a line found on the page by a third
     or more are dropped;
  2. joins the boxes of one reading: the digits of a large panel are far taller than the text the detector learned, and a readout comes back in parts (a box for each pair of
     digits, a box with only the top half of a digit, a lone point). Boxes at least 24 pixels tall, of which the shorter is at least 0.35 of the taller, that overlap on a row by at
     least half of the shorter box and lie at most 0.6 of the taller box's height apart are grouped left to right, a box joining the first group it fits (tested against the group's union)
     unless the union would be more than 1.3 times as tall as its tallest member. The union of a group of two or more boxes is added as a further candidate line when it is at
     least 1.25 times the area of the largest member; the parts stay. After reading, a union read with confidence 0.85 or more replaces the lines of which 60 % or more lies inside it;
     a union read less surely is dropped, and the parts stand as they were read;
  3. takes the quarter turn from the detector's orientation head when it is at least 0.5 sure, and tries the page as it is, that turn and its opposite (the head is trained on text and
     is right about the axis of a display but not about its direction, and takes a large display on a plain panel for a page lying on its side); with no turn it tries the page as it is;
  4. cuts a printed legend off the end (or start) of each detected line, since the detector boxes `12:00 AM` as one line: in the box, ink is split into runs wherever the
     columns are empty for at least 0.08 of the box height, and the first or last run is a legend when its ink height is between 0.3 and 0.75 of the tallest run and its
     width is at least 0.5 of the box height (a minus sign, a decimal point or a colon are lower still and stay with the digits). The legend is read as its own line by the
     ordinary recognizer and kept only at confidence 0.9 or more, else dropped; it is added to the page as a separate block after the display lines;
  5. reads each turn with the display recognizer alone, a detected box being the whole strip (no narrowing to the ink band, which cuts the digits of a display in
     halves), and names a line a display line when the identifier gives the `Qseg` class a probability of 0.5 or more;
  6. keeps the blocks of which every line has confidence 0.5 or more and a reading with at least one digit or two letters;
  7. picks the turn whose kept lines have the larger score: for each line of two or more characters (a turned-over display reads as stray single characters; all lines count only
     when there is no longer one), its characters counted as 1 for a digit or symbol, 0.25 for a letter and 0 for a space, times the square of its confidence (a display shows digits, and
     turned half way a 7 reads as an L; a line the recognizer was unsure of is as likely a speck as a reading), summed over lines. The page as it stands is tried first and a turn replaces it
     only by a larger score.
  The kept blocks are put among the ordinary blocks by their top edge; ordinary lines that were read with less than 0.5 confidence, or lie under a display line (it covers a third of their box) and were read less
  surely, are dropped, which is what becomes of the marks the ordinary reading made of the segments (not on pages with tables or key-value pairs). When the look
  finds a display, the angle search and the unread rule are skipped for the page; otherwise the page keeps the ordinary reading.
- **Reading.** Words carry `script: "Qseg"` when they have no letters (digits, point, minus, colon) and the script of their letters otherwise, by the rule in
  `model-container-v1.md`. The Latin-only steps (word joins, separators, digit look-alikes, stray accents, the noise filter) are not applied to display lines, so a
  decimal point or colon stays attached to its digits as the recognizer read it. Display words are never put in right-to-left order.
- **Options.** `OcrOptions.ReadDisplays` (default true) switches the look off for a call.

## Indented JSON

In the indented form, a box (`bounds`), a quad, a `toPdf` matrix and the number lists (`cells`, `words`, `key`, `value`) are written on one
line each (`"bounds": [10, 20, 30, 40]`). Member names, order, rounding and values are those of the compact form, which is unchanged byte
for byte.

## Compatibility

A reader of version 1 accepts documents with additional members. Documents written by a future version 2 are rejected with
the version in the message.
