# Page detector `dbnet-lite-v1`

`dbnet-lite-v1` is [`dbnet-lite-v0`](detector-v0.md) with three optional changes. Everything else is as in v0: inputs, outputs, pre- and post-processing, layer types (convolution, 3x3 depthwise convolution, ReLU, nearest 2x upsampling, addition, channel mean, linear), tensor naming, the evaluation-order freedom and the numeric rules in [numerics.md](numerics.md). There is no new layer type, kernel size or dilation.

A v1 file with `layout16_blocks` absent or 0 and `orient16` absent or false is exactly the v0 graph. The v1 members are an error in a file whose architecture is `dbnet-lite-v0`.

## 1. Stride-16 context branch for the layout head

With `layout16_blocks` = *n* > 0 and width `layout16` = *w16*:

```
p16 = lat2 + up2(lat3)                       (as in v0; p16 is not smoothed)
g   = DW(fpn -> w16)(p16)                    layout16.0
g   = DW(w16 -> w16)(g)                      layout16.1 .. layout16.(n-1)
m   = conv1x1(g), w16 -> layout, bias, no ReLU      layout_mix
h   = DW(fpn -> layout)(p8) + up2(m)         layout.0 output plus the upsampled mix
h   = layout.1 ... layout.(layout_blocks-1)  as in v0
layout = layout_out(h)                       as in v0
```

`layout` is the config's layout width, `fpn` its FPN width. The 1x1 convolution commutes with nearest upsampling, so the multiply runs on the map that is four times smaller. All branch maps are at stride 16: height `H/16`, width `W/16`. Because the padded input is a multiple of 32, `H/8` and `W/8` are always exactly twice `H/16` and `W/16`, so the upsample never meets a partial pixel; the stride-32 map may be odd (`W = 160` gives 5 columns), which the tests cover. The addition is one fp32 addition per element and commutes, so its order does not matter.

Tensors: `layout16.<j>.dw.weight/.bias` (`[c,1,3,3]`, `[c]`) and `layout16.<j>.pw.weight/.bias` for `j < n` (the first block has `fpn` inputs, the others `layout16`), and `layout_mix.weight` `[layout, layout16, 1, 1]`, `layout_mix.bias` `[layout]`.

## 2. Orientation from two scales

With `orient16` true the four logits are one linear layer over the concatenation `[mean(stage2 output), mean(stage3 output)]`, stage 2's channels first; `orient.weight` is `[4, widths[2] + widths[3]]`. Each mean is the row-major fp32 sum over the map divided by the position count ([numerics.md](numerics.md)); each logit is one dot product over the `widths[2] + widths[3]` joined values in the 16-lane order (the lanes continue across the join: the concatenation is one vector), plus the bias.

## 3. Widths and depths

They come from `config` only. The 0.2.0 configuration is `widths [32, 72, 176, 288]`, `depths [2, 3, 6, 4]`, `fpn 48`, `text 32`, `layout 96`, `layout16 160`, `layout16_blocks 4`, `orient16 true`.

## Line axis (post-processing, any detector version)

A text line's component of the text map also gives the line's own axis, used to read lines that lean (a photographed page keeps some
perspective lean after the page-wide deskew). The text map and the component are those of [detector-v0](detector-v0.md#post-processing);
nothing about the boxes changes.

For a component of `n >= 12` cells (cell `(x, y)` has its centre at `(x + 0.5, y + 0.5)` in cell units, one cell = 2 network pixels), with
mean `(mx, my)` over the cell indices and `a = Var x`, `b = Cov(x, y)`, `c = Var y` (divisors `n`, sums in the order the flood fill visits the cells):

- `h = (a - c) / 2`, `d = sqrt(h*h + b*b)`; no axis when `d <= 1e-9`.
- `cos 2t = h / d`; `cos t = sqrt(max(0, (1 + cos 2t) / 2))`, `sin t = sqrt(max(0, (1 - cos 2t) / 2))`, negated when `b < 0`. The axis points right (`cos t >= 0`); `sin t > 0` means the line descends to the right.
- Eigenvalues `major = (a + c)/2 + d`, `minor = max(0, (a + c)/2 - d)`; `elongation = major / (minor + 1/12)` (one cell's own variance).
- The line frame has its origin at the centroid `(mx + 0.5, my + 0.5)`, `u` along the axis and `v` across it, pointing down: `u = dx*cos t + dy*sin t`, `v = dy*cos t - dx*sin t` for a cell centre offset `(dx, dy)`. Its extent is `[min u - 0.5, max u + 0.5] x [min v - 0.5, max v + 0.5]`, then grown on every side by `0.75 * text_expand * min(length, thickness)` like the axis-aligned box.
- Everything is scaled to page pixels by `2 / scale` (the text map stride over the page scale). The page point of `(u, v)` is `(cx + u*cos t - v*sin t, cy + u*sin t + v*cos t)`.

Only `+ - * /` and square roots are used, so the axis is bit-identical on every platform and degree of parallelism.

A line is **read along its axis** when its axis passes all of these; otherwise it takes the axis-aligned path described in the engine's
line-crop rules, unchanged:

| test | value |
|---|---|
| cells | at least 20 |
| elongation | at least 100 (the component is about ten times longer than thick) |
| `|sin t|` | at least `sin 0.3 degrees`, and at least `0.15 * thickness / length` (the angle of a short, thick component is not believed), and at most `sin 15 degrees` |

The values were chosen on held-out camera-simulated pages and on straight pages (so that straight text stays on the axis-aligned path).

Reading a line along its axis:

1. **Ink band.** The detected rectangle is sampled into an upright strip of one-pixel cells (below), and the usual ink-band rule (the main band and any band holding at least 40% as much ink) finds the line's ink rectangle in the line frame; each band is one line.
2. **Crop.** The crop rectangle has the margins of the axis-aligned rule (a quarter of the line height above and below, half of it left and right, the height raised to 0.85 of the page's median) but is taken in the line frame and is not clamped to the page. It is sampled (below) and scaled to the model height exactly as an axis-aligned crop.
3. **Words.** A word's extent along the line comes from the alignment; its rectangle is the ink inside that extent and the line's rows, found on the line-frame pixel grid with the page pixel under each cell centre (nearest pixel). Its `quad` is that rectangle's corners (top-left, top-right, bottom-right, bottom-left of the text's own frame) mapped to the page, and its box is the box around the quad. Characters use the same rows and their alignment edges. A line's `quad` is the smallest rectangle in the first word's direction that holds all its words' corners.
4. **Reading order** sees the straightened ink rectangle, unrotated, placed at the centre of the tilted one.

**Sampling.** The value at a page point `(px, py)` (pixel `(x, y)` covers `[x, x+1)`) is bilinear between the four pixel centres around it: `fx = px - 0.5`, `x0 = floor(fx)`, `wx = fx - x0`, likewise `y`; neighbours outside the page repeat the edge pixel; `top = p00*(1-wx) + p10*wx`, `bottom = p01*(1-wx) + p11*wx`, `value = top*(1-wy) + bottom*wy` in double precision, rounded half up to a byte. No fused multiply-add is used, so the bytes are the same on every platform.

## Ink on camera photos (page reader, any detector version)

The ink inside a detected line (the ink band, the line's ends, the word rectangles) is found with the page's Otsu threshold: ink is the
smaller class. On a photo whose light falls off across the page one threshold cannot fit every line, and a line the threshold does not
fit loses its ends or its words. The page reader therefore binarizes lines of **camera photos** by itself. A page is a camera photo when
the detector's noise estimate `sigma` (see the page-conditional threshold below) is above `0.1`; screenshots and clean renders have flat colours,
and pages without a noise estimate (a model without the rule) are never treated as photos. On every other page nothing here applies and the
output is unchanged.

On a photo, for each detected line (axis-aligned rectangle, or the straightened strip of a line read along its axis):

1. **Line threshold.** Let `H` be the histogram of the line's gray values and `(t, bright)` Otsu's threshold over `H` with ink as the smaller class.
   The line uses `(t, dark ink)` instead of the page's when
   - the page reads ink as bright, at least half of the page's detected lines read ink as dark by their own Otsu threshold, and this line does too
     (the page threshold was fixed by the dark majority of a shadowed photo; a dark-mode screen has bright ink in most lines and keeps the page's reading); or
   - the page reads ink as dark, more than half of the line's pixels are at or below the page's threshold (the threshold lies inside the line's
     paper), and the line's own reading is dark ink with `t` different from the page's.

   The line's own reading is used only when it is credible: the pixels at or below `t` are at least 1.5% of the line, and the mean gray of the
   rest exceeds the mean of those by at least 40. Otherwise the page's threshold stands. The threshold then serves the ink band, the line's ends and
   the word rectangles of that line.
2. **Line ends.** After the ink band is found, an end of the line's ink that is more than 0.8 of the band's height short of the detected
   rectangle's end (left or right, along the line) is moved to the detector's end. Print at the end of a line is where blur and uneven light leave
   it faintest, and a crop that stops there loses the words.
3. **Word rectangles.** On every page: when the ink found inside a word's aligned extent is narrower than a quarter of the extent (and the extent is
   at least half the line's height), the word's rectangle is the aligned extent over the line's rows, as when no ink is found. A rectangle of a pixel or
   two otherwise tears the word out of its line in reading order.

## Line ends (page reader, any detector version)

The detector's box is a few pixels uncertain at the ends of a line, and a box that stops inside the last letter (or just before it) leaves
the ink band, and with it the crop the recognizer reads, a letter short: `Nairobi` read as `Nairob`. Measured on exact-truth pages, the box
ends about 1 px inside the ink on typical lines and a letter or more inside on a few percent of them. After the ink band of a line is
found, each end is therefore followed outwards, on every page. (On a noisy page, one the photo rule above applies to, the rule that takes the detector's end when the ink stops more than 0.8 band heights short runs first, and the end is then followed like any other.) Let `B` be the band's height in pixels.

1. **Follow.** From the band's last ink column, scan columns outwards over the band's rows. A column has ink when any of its pixels is on the
   ink side of the threshold the band was found with. Scanning stops at the first run of more than `max(1, round(0.25 * B))` columns without
   ink (a letter gap is below this, a word gap above it), at `1.0 * B` columns from the old end, at the page edge, or at the box of the
   nearest other detected line on the same row (two lines overlapping vertically by at least half the smaller height; the line on the side of
   this one's centre that the end is on). The candidate end is the last column with ink.
2. **Letters only.** The candidate is taken only when the stretch gained is at least `ceil(0.25 * B)` columns and its ink pixels are at most 0.65
   of its area (stretch columns times `B`). A shorter stretch is the letters' anti-aliased edge, and moving the crop for it only shifts what the
   recognizer sees by a pixel. A stretch that is mostly ink is a button, a rule or a border, not letters. Otherwise the end stays.
3. The two ends are decided independently. Nothing else about the strip changes; the crop rule (margins of half and a quarter of the line's
   height, scale) applies to the new extent.

Without step 2, about one strip in ten on screenshot pages grew by a whole line height onto the fill of buttons and bars. The constants
(0.25 gap, 1.0 reach, 0.25 minimum, 0.65 fill) come from a sweep of seven variants over generated layout and screenshot pages.

**Noisy scans.** A photocopied or scanned page is noisy enough to be a "photo" in the sense of the page rule (noise estimate over the threshold), so
the text map is cut at 0.5 and a box stops a letter or two short at an end: a trailing minus sign, the last digit of an account number, the first
letter of a description. The rule above therefore runs on these pages too, with the same bounds as on a clean page, and the neighbour limits (the box of
the nearest other detected line on the row) are computed on every page. On generated scans (150 to 300 dpi, 0.5 to 8 degrees of skew) a lost last
character was 37 of 78 misread amounts (`160.97-` read `160.97`, `447957` read `44795`); it is 10 of 43 now.

**Lines read along their own axis.** The strip of a leaning line (see Line axis) is cut from the page `ceil(1.0 * T)` pixels past the component at each end, `T`
being the component's thickness, so the ink can be followed out of the component with the same rule; which rows are the line is still decided inside
the component's extent. Before, the strip ended where the component did and the rule could not move the end.


## Signs beside a number (page reader, any detector version)

The minus of an amount (`-1,370.35`, `4,981.95-`) is a thin stroke a few pixels from its digits. The detector's box often ends inside it or just before it, and the recognizer does not read ink that lies in the margin of its crop, so a line came back as the bare number. A line whose first or last word is a number (at least two digits, not already starting or ending with a minus or bracket) is therefore checked for a sign beyond the ink of its crop, on the scaled crop the recognizer was given (dark ink on a light ground only; lines recovered from faint text and the parts of a dot-leader line are left alone):

1. The columns past the end of the ink are inspected up to 0.8 band heights out (the band is the ink's height). An ink threshold at the page's own value, moved 0.3 of the way to the crop's median gray, is used, because scaling a crop down thins and lightens a stroke of two or three pixels.
2. The first runs of inked columns are looked at, nearest first. A blank stretch before a run may be at most 0.5 band heights. A run of at most 2 columns touching the ink is the fringe of the last letter and is skipped. A run is a minus when it is at least 3 columns and 0.08 band heights wide, at most 0.5 band heights wide, at most 0.25 band heights (and at least 2 rows) tall, centred between 25% and 75% of the band height, and at least 1.5 times longer than it is tall (a run the ink touches is not judged on length, because the box may have cut it). A run that reaches the edge of the crop is judged by the part that is visible. Anything else ends the search: a full stop sits low, the dots of a leader are square and apart, a rule is taller or longer, the edge of a letter is narrow.
3. When a minus is found, the line is read a second time with its ink box widened to include the mark (the crop rules of the first reading apply to the wider box, in the page frame for upright lines and in the line's own frame for tilted ones). The second reading replaces the first only when its text, spaces ignored, is the first with one `-` (or `−`, `–`, `—`) added at the start, at the end, or both; otherwise the first reading stays. So a sign is added only when the recognizer reads it from the pixels, and nothing else in the line can change.

The constants are in `SignRescue` and were picked on held-out generated scans, phone captures, tables and fax pages. Parentheses and `CR`/`DR` suffixes are not searched for. Measured effect and the remaining causes are in the changelog entry.

## Joined lines on flat pages (page reader, any detector version)

Lines set solid (leading barely above the type size, as in statute and report text) touch row by row: a descender reaches the next line's
ascenders, so no pixel row between two lines is empty. The detector can then box two or three lines as one, and the ink-band rule above
(a gap of more than an eighth of the box height ends a band) cannot cut it. A recognizer line crop that holds two lines reads as noise. On
**pages that are not camera photos**, with at least 8 detected lines:

1. **Typical box.** `T` is the median height of the page's detected boxes (faint-text recoveries left out).
2. **Tall band.** A band of ink rows (found as above, rows counted over the box's width) at least `ceil(1.5 * T)` rows tall is cut.
3. **Valley.** Let `count[r]` be the ink pixels in row `r` over the box's width, `above(r)` and `below(r)` the densest rows on either side
   within the band. A row is a valley when `count[r] <= 0.2 * min(above(r), below(r))` (so it lies between two dense bands, not in one
   line's ascender or descender rows) and at least `max(2, floor(R / 2))` rows remain on each side, `R` being the reference height
   (`T` at first). The valley with the smallest ratio is the cut (ties: nearest the band's middle); the cut row belongs to neither part and
   blank rows at the cut ends are trimmed.
4. **Again.** Each part is cut again by steps 2 and 3 while it is at least `ceil(1.5 * R')` tall, with `R'` the smaller of `R` and its
   sibling's height. A box of three lines of small type is cut twice; two lines of normal type once.
5. **No duplicates.** A box is often drawn over a line that has a box of its own (the lines of a shaded note beside running text). A part
   is dropped when another detected line that is shorter than this box and shares at least half of the narrower width covers at least half
   of the part's rows. When every part would be dropped, all are kept.
6. The parts go through the ink-band mass rule with a lower bar than ordinary bands: a part is kept with a tenth of the heaviest part's
   ink (ordinary bands need 40%), because a short last line has little ink beside a full one. Each part's horizontal extent is taken from
   its own rows.

7. A box this tall is cut upright first (the principal axis of a component that joins lines leans with them, and straightening along it
   smears the rows between the lines). If it was cut, the parts are used; otherwise the box goes on as any other, along its axis if it
   leans (see "Line axis"), where the same cut is tried in the straightened strip with `T` unchanged and without step 5.

Without step 5 a line already read through its own box was read twice. The constants (1.5, 0.2, the cover share 0.5) were chosen on held-out
real-PDF pages (IRS layout, scans) and on generated solid-set pages; on those, a tall-band factor anywhere from 1.2 to 1.7 gives identical
output, and a valley share of 0.35 made generated layout pages worse by splitting single lines.

## Evaluation order and memory

As for v0, every output value is an independent sum, so a port may evaluate whole or in bands. The C# reader keeps the v0 banded stages; the stride-16 branch runs on whole stride-16 maps (a quarter of the stride-8 map's size), `p16` is kept until the branch has consumed it, and stage 2's channel means are taken before stage 2 is dropped. On an A4 page at the 0.2.0 widths the scratch in use at once peaks at 24.3 MB at degree 1 (22.8 MB for v0 at its own widths).

## Reader checks

Before a tensor is read or a buffer allocated: `layout16_blocks` is in `[0, MaxConvBlocks]` and counts toward the total block limit with the backbone and the layout head; `layout16` is positive and within `MaxLayerWidth` when the branch exists; the stride-16 buffers are checked against `MaxActivationElements` with the other activation sizes; every tensor shape is checked against `config`. `orient16` must be a boolean.

## Tolerances

As in [numerics.md](numerics.md), with these additional layers against the float64 evaluation: `p16` Atol 4e-6, `layout16` 5e-6, `layout_mix` 5e-6 (Rtol 1e-5). `layout_feat`, `layout` and `orient` keep their v0 values. Worst error measured on random-weight models at the 0.2.0 widths and a narrow model, on every path, as a fraction of the tolerance: `p16` 0.24, `layout16` 0.38, `layout_mix` 0.29, `layout_feat` 0.55, `layout` 0.39, `orient` 0.14. Against PyTorch fp32 fixtures at the 0.2.0 widths (and a second model with the branch only) every layer differs by about PyTorch's own fp32 error.

## Page-conditional text threshold (post-processing, any detector version)

Camera pages carry sensor noise that the detector sometimes turns into faint speckle; on them a higher text threshold reads better, while
on scans, screenshots and clean pages the manifest's `text_threshold` is right. A model may carry a rule that picks the text threshold
per page. It needs all three members of `config.postprocess`; with none of them the rule is off, with some of them the file is rejected.

| member | meaning |
|---|---|
| `rule_sigma_min` | the page's noise estimate must be above this |
| `rule_junk_max` | the page's speck density must be below this |
| `rule_text_threshold` | text probability above which a cell is on, on pages the rule selects (0.5 is logit 0) |

**Noise estimate `sigma`.** Take the gray page at detector scale: the page resized so that its long side is 1024 pixels (the resize of
the network input, before padding), unpadded area only. Apply the 3x3 kernel `[[1,-2,1],[-2,4,-2],[1,-2,1]]` to every interior pixel
(`(h-2) x (w-2)` responses; a page under 3 pixels in either direction has `sigma = 0`). Build the exact integer histogram of the absolute
responses (0 to 2040), take the lower median (the value at rank `(n+1) div 2`, counting from 1, n the number of responses) and divide by
4.047. This is Immerkaer's noise estimate (Immerkaer 1996, "Fast noise variance estimation") with the median of a half-normal
distribution, 0.6745 x 6, in place of the mean. The median is an integer, so `sigma` is exact.

**Speck density `junk`.** In the text map (probabilities, one per cell, padding included), count the 4-connected components of
cells with probability above 0.3 that have 2 to 12 cells and a mean cell probability below 0.5. This count always uses 0.3, whatever
`text_threshold` is. Divide by the map's cell count times 4, over 10^6 (the map has stride 2, so a cell stands for 4 input pixels).

**Rule.** If `sigma > rule_sigma_min` and `junk < rule_junk_max`, label the text map with `rule_text_threshold`; otherwise with
`text_threshold`. Nothing else changes: boxes, axes, layout regions and orientation are computed as before from the chosen labelling.
`sigma` is computed only for models that carry the rule. The integer histogram makes it identical on every platform; the speck density
depends on the text map, so it is as reproducible as the map.

Constants of the first model with the rule, chosen on held-out pages (camera-simulated pages gain; clean, layout and screenshot pages
have `sigma` under the minimum): `rule_sigma_min` 0.1235, `rule_junk_max` 0.6358, `rule_text_threshold` 0.5. The script
`training/export/add_postprocess_rule.py` adds the three members to an existing container without touching the tensors.

`dbnet-lite-v1` 0.2.2 is 0.2.1 with these three members added and the manifest version changed: the tensor bytes are identical to 0.2.1's,
so the forward-pass parity fixtures of 0.2.1 apply unchanged. Only the page-level behaviour differs.

`dbnet-lite-v1` 0.3.0 has the 0.2.x architecture and tensor layout with new weights (a fine-tune of 0.2.1 on windows of real web pages and
light-on-dark synthetic pages, blended 1:3 with its starting weights). Its page rule is `rule_sigma_min` 0.1235, `rule_junk_max`
1,000,000 (the junk-density condition never holds back the rule) and `rule_text_threshold` 0.5. It has its own forward-pass fixtures.

## Faint text on dark backgrounds (post-processing, any detector version)

Light text a few percent brighter than a dark background (small menu and footer text on dark bands) reaches the text map with
probabilities of only a few percent, below `text_threshold`, so the ordinary labelling misses it. A model may carry a second,
much lower threshold that is used only where the text sits on a dark background. All five members of `config.postprocess` are given
together, or none (some of them: the file is rejected). Without them nothing below applies and the output is as before.

| member | meaning |
|---|---|
| `faint_text_threshold` | text probability above which a cell is on in the second labelling (0.02 in the first model) |
| `faint_bg_max` | largest median gray value (0 to 255) of a candidate's cell box that counts as a dark background (110) |
| `faint_min_cells` | fewest cells of a candidate (6) |
| `faint_min_aspect` | smallest width over height of a candidate's cell box (1.5) |
| `faint_min_confidence` | smallest calibrated word confidence kept from a recovered line (0.9) |

**Candidates.** Skipped on pages where the page-conditional rule above chose its threshold (camera pages). Otherwise: the cells of every
ordinary component and their 8-neighbours are removed from the map (so a line's own fringe is never a candidate), the rest is labelled
with `faint_text_threshold` (4-connected, as the ordinary labelling) and a component is a candidate when it has at least
`faint_min_cells` cells (and at least the ordinary minimum), its cell box is at least `faint_min_aspect` times as wide as tall, it does not
overlap an ordinary component's cell box by more than a third of the smaller box, and the median gray value of the pixels under its cell box
(detector-scale page, one cell is two pixels) is at most `faint_bg_max`.

**Extension.** The map holds only the most visible stretch of a faint line, so the candidate is followed along its rows on the gray page: a column of
the candidate's rows has ink when one of its pixels is at least 5 above the median and the column's mean is not above `faint_bg_max`; the box grows
left and right over ink columns, across gaps of up to its own height (at least 6 pixels), and stops before an ordinary line that shares at least half its
rows. The box is then grown like an ordinary line (`k * text_expand` of its shorter side), and dropped when it covers more than a quarter of the smaller of
itself and an ordinary line's grown box.

**Order.** Recovered lines come after the ordinary lines; they take no part in snapping layout regions to lines.

**Reading.** A recovered line is cropped and recognized like any other, but (a) it takes no part in the page's typical line height, so the other
lines are cropped exactly as without it, (b) words under `faint_min_confidence` and single-character words are dropped from it, (c) a line that has no
word left, or whose ink box covers more than a quarter of the smaller of itself and an ordinary line's ink box, is dropped. The page therefore
changes only where a recovered line survives.

The script `training/export/add_faint_rule.py` writes the five members into a container's manifest and leaves the tensors untouched.
Constants were chosen on held-out tune pages only (screenshots of real pages, synthetic screens, scans, layouts, phone pages and receipts): on every
tune set except the real-screenshot one the output is byte-identical to the container without the members.

## Lone digits (post-processing, any detector version)

A quantity, a line number or a one-digit table cell is a small isolated mark. The text map stays under the page's text threshold on most of them, so the ordinary labelling never reports them. After the ordinary lines (and the faint lines) have been found, and only when the page has at least 3 ordinary lines, the text map is labelled again at probability 0.10 on a copy in which every cell of an ordinary component, and every cell next to one, is masked. A component of that labelling becomes a **lone-digit line** when all of these hold (cells are text-map cells; H is the median height of the ordinary components):

- at least 2 cells;
- its height is between 0.6 H and 1.6 H, and its width is at most 3 times its height;
- it does not overlap an ordinary component (the faint-text overlap test: more than a third of the smaller box);
- it shares at least 0.6 of its height with the rows of some ordinary component;
- its grown box (the ordinary growth rule) does not overlap an ordinary or faint line by more than a quarter of the smaller box.

At most 600 such lines are kept per page, and at most `MaxLinesPerPage` lines in all; examining more components is never an error. Lone-digit lines come after every other line, take no part in the snapping of regions, and carry a minimum confidence of 0.9. The page reader reads them like any line and keeps only words made of one to four digits `0`-`9` with calibrated confidence of at least 0.9; every other word read from them is dropped before the noise filter. A page with fewer than 3 ordinary lines, or whose model sets the labelling threshold to 0, behaves as before. The constants are fixed; they are not part of the model manifest.


## Columns of vertical text and lines of unspaced scripts (page reader, any detector version)

Everything in this section runs only when an installed recognizer reads a script beyond Latin, Greek and Cyrillic (the engine has a family recognizer); with the bundled recognizer alone a page is decided exactly as before. It looks at the detected boxes and at the ink inside them, never at how the text map was trained, so a map that marks each horizontal line and each vertical column as one region gives the lines directly and a map that is broken or joined is repaired. The constants are fixed; they are not part of the model manifest.

**Column test.** Take the ink inside a detected box (pixels on the ink side of the page's binarization level) as a tight box, `w` wide and `h` tall. The box is a *column of vertical text* when all of these hold:

- `h` is at least 2.5 `w`;
- at least 0.75 of the `h` rows hold ink (characters set one after another leave only small gaps);
- the runs of rows with ink in them, a blank stretch of up to `w/10` rows not ending a run, are on average at least 0.45 `w` long (a character is about as tall as the column is wide; the lines of a narrow column of horizontal text are far flatter).

A detected box with `h < 1.5 w` is not tested. A page needs two such columns, or one whose aspect is at least 4, before any box is treated as a column.

**Columns.**

1. *Seeds* are the boxes that pass the column test. Their median width is the page's typical column width `c`. A box with `h` at least 4 `w` that fails the column test (its characters are mostly small marks or sideways Latin) is a *weak seed*: when the page has at least two seeds, a weak seed between 0.6 `c` and 1.6 `c` wide becomes a seed too, and is cut and read as a column like the others.
2. A *fragment* is any other ordinary line (not faint, not a lone digit) that is at most 1.3 `c` wide and less than twice as wide as tall. Seeds and fragments are linked when they share at least 0.6 of the narrower width and the vertical stretch between them is at most 1.2 times the narrower width; the linked groups that hold a seed, or whose united ink box passes the column test as a whole (every piece of a column the map cut short can fail it alone), are *column groups*, and each group's united box is one vertical line (`DetectedLine.Vertical`). Fragments outside a column group stay horizontal, so a vertical body with horizontal headings, captions and page numbers reads as a mixed page.
3. A group wider than 1.7 times the lower-quartile group width is cut where the ink between columns is empty: the ink counted per page column inside the group's box is cut at the deepest valley (at most 0.2 of the weaker side's densest column, at least 0.4 `c` from either end of the piece), repeatedly while a piece is still wider than 1.7 `c`. The cut column and blank columns next to it belong to neither piece.
4. A vertical line is cut as the horizontal path cuts a line, turned: the ink columns inside its box are grouped (a blank stretch of more than an eighth of the box width, at least 2 columns, ends a group); the group that holds most of the ink and every other group with at least 40% as much ink are lines; lighter groups that do not touch the box's side edge, lie within 0.75 group widths of a kept group and do not stick out beyond it by more than a quarter of its width (ruby, small marks) are united with it. The ends are followed up and down along the column through gaps of at most a quarter of the column width, for at most one column width, never into the neighbouring column above or below, and only for a gain of at least a quarter width with ink fill at most 65% (the *Line ends* rule, turned). The result is a strip with the frame of `docs/spec/oneocr-page-v1.md` (Scripts, "Vertical lines").

**Lines of unspaced scripts.** Two ordinary, non-vertical boxes that the text map cut at the gap between characters are one line when at least one is at most 4 times as wide as tall (a piece of a few characters, not a line), they share at least 0.7 of the shorter one's height, the shorter is at least 0.7 of the taller, and the horizontal gap between them (negative when they overlap) is at most 0.5 of the shorter one's height, their vertical centres differ by at most a quarter of it, the united box is at most 1.3 times as tall as the taller (neighbouring lines that lean over the page are staggered, pieces of one line are level), and the ink inside the two boxes is at most 0.35 of the ink height apart (the boxes are grown past the ink, so their own gap says little). Chains of such boxes are united. The gap of a word is wider than that in every script written with spaces, so word-separated pieces stay apart; words of unspaced scripts are cut after recognition, from the ink gaps of the line (see "Scripts" in the page spec), never before it.

**Marks above and below a line.** The ink band of a horizontal line (the rows of its detected box that hold most of the ink, a blank stretch of up to an eighth of the box height not ending a band) drops lighter bands as the edge of a neighbouring line. In a page read with a family recognizer, a lighter band is instead united with the main band when it does not touch the first or last row of the box (an ascender or descender of a neighbouring line comes in from the edge; a mark of the line itself floats inside), lies within 0.75 main-band heights of it, and does not stick out sideways beyond the main band's ink by more than a quarter of its height. This keeps Arabic dots, Hebrew points, the marks over and under Indic letters (the headline itself is in the main band), small kana marks and the like. The crop margins and the end-following rule are unchanged; they depend on geometry only.

**Page orientation.** A page set in vertical columns has the sharper projection profile on the quarter-turned page, like a sideways page of horizontal text, and a Latin recognizer reads neither. When a recognizer that reads a script that can be set vertically is installed and the classical decision finds the turned profile at least 3 times as sharp, it first asks whether the page is made of columns: the page's ink counted per page column is cut into bands (a blank stretch of more than max(3, width/200) ends a band), and the page is vertical when at least two bands, each between 6 pixels and a quarter of the page wide and separated from the previous band by at least a quarter of the narrower, pass the column test, and together hold at least 60% of the page's ink. Such a page is not turned. The detector's orientation head is acted on as before: a head that labels vertical pages as upright decides them correctly, and one that does not turns them (the head is trained, so that is a training matter).

## Annotation marks beside ideographs (recognizer output, any recognizer for ideographs)

Some pages set a pronunciation guide (bopomofo, ruby) as a small stack of symbols beside every ideograph. The ink is real but it is no character of the text, and a recognizer trained on plain lines reads each stack as one stray symbol or letter between two ideographs (`中 !國 $大 陸`). Such a line is recognized by the density of its strays, and they are taken out of the recognizer's runs before the words are made, so the line text, its confidence and the word boxes are those of the remaining characters.

Runs are the recognizer's characters after the CTC collapse. This runs for non-vertical lines of a recognizer whose charset holds ideographs, kana or Thai (the characters written without spaces), and for no other recognizer.

1. A charset entry is a *stray candidate* when it is a single character in one of these sets: the ASCII symbols ``! # $ % & * + : ; = ? @ ^ _ ` | ~`` and the lower-case letters `a`–`z`, Latin-1 U+00A1–U+00BF except U+00B7, U+00B2, U+00B3 and U+00B9, plus U+00D7 and U+00F7, U+2020, U+2021, U+2030, U+2031, the currency signs U+20A0–U+20CF, the block and geometric shapes U+2580–U+25FF, U+301D–U+301F, the half-width forms U+FF61–U+FFDC and U+FFE0–U+FFEE. Brackets, quotes, `- . , / \`, capital letters, digits, spaces, the CJK and full-width punctuation, kana, ideographs and every other script are never candidates: they appear between ideographs in running text (`A型`, `(旧`, `VS`).
2. A *stretch* is a maximal sequence of candidates in the run list. A stretch of one or two candidates whose neighbours are each an ideograph, kana or Thai character, or an end of the line, is a *stray stretch*. A longer stretch (a Latin word, a rule, a leader), and any candidate touching a digit, a space or a character of another script, is part of the text.
3. A line loses its stray stretches when it has at least 3 stray candidates in them and at least 0.15 as many as it has ideograph, kana and Thai runs. Otherwise nothing changes.

The constants were chosen on a new-seed tune cut of Traditional Chinese Wikipedia pages set in a font that draws bopomofo beside every character, and checked on the same pages set in two plain fonts and on the development web rows, where the rule changes almost nothing (the shares 0.25, 0.15 and 0.10 were compared; 0.10 starts to change plain pages).

## Display regions (post-processing and page reader, detectors with a `display` class)

A detector may name a ninth layout class, `display` (`config.layout_classes` ends with it; a class is trained unless `layout_trained` leaves it out, and only `form_field` and `checkbox` are untrained when the list is absent). Its regions are reported with the page-model role `display`. A detector without the class is decoded exactly as before.

Two things change inside `display` regions (a region is a layout component over the layout threshold, grown like any other; at most 32 per page):

1. **Lower text threshold.** Cells of the text map inside a display region that are above probability `DisplayTextThreshold` (0.15) but outside the page's ordinary lines and their one-cell fringe are labelled again. A component of at least 6 cells (`DisplayMinCells`) that overlaps no other line by more than a quarter of the smaller box becomes a line, after the faint and lone-digit lines. At most 64 such lines per page.
2. **Tilt of short lines.** A line whose centre lies in a display region is read along its own axis when its component has at least 12 cells and an elongation of at least 12 (a text line needs 20 and 100): a readout is a few characters wide and never reaches the 10:1 shape of a text line.

The four constants are internal and set from the display dev sets; a recognizer with calibration fitted on display lines may need them picked again.

3. **Quarter turns of a weakly read page.** A page whose first reading is weak (see the angle search in `page-orientation-v1.md`) and holds a `display` region is also read turned by 90, 180 and 270 degrees before the small angles are tried. A turned reading wins when the sum over its words of at least 0.5 confidence of confidence times length is at least 1.1 times the first reading's; the search then ends. The page's orientation is reported as for any other turn.
4. **One line per readout.** After the page is read, a line of a block whose centre lies in a `display` region is split at its cell starts (two numbers of a device on one row are two readings), each part with the box and length-weighted confidence of its own words. Words and their order are unchanged.
5. **Stray single characters.** On a page that has a `display` region, after the split: a line of one character is dropped when the display region its centre lies in holds a line of two or more characters, and a one-character line outside every display region is dropped when some display region holds such a line. A region whose only lines are single characters keeps them, longer lines are never dropped (a small line may be a second readout), and pages without a `display` region are untouched.

## Display refiner (second detector for device displays)

A page detector can be followed by a *refiner*, a second model of the same architecture (`dbnet-lite-v1`, a `display` layout class, loaded with the same reader and run by the same kernels) trained only on crops of device-display windows. The page detector runs first, exactly as before. Then, for each candidate window, the refiner reads a crop and its lines replace the page detector's lines inside the window; only pages that have a candidate window pay for the second model. A page with no window is detected as without a refiner. `OcrOptions.RefineDisplays` (default true) turns it off per call; an engine without a refiner ignores it.

**Candidate windows** (page pixels, in this order, then merged):
1. every `display` region of the page detector;
2. clusters of short lines (switched off by default: on document pages they are page numbers and short headings, and reading them again changed most pages of every document set): a *seed* is a line at least 0.006 of the page's long side tall and at most 6 times as wide as tall; seeds whose boxes are within 2 line heights (the taller one) of each other, in both axes, form a cluster; the window is the cluster's box grown by 2 median line heights on each side. Only pages with at most 40 lines get derived windows.
Windows that overlap by 0.3 of the smaller one are merged (the box of both); a window over 0.6 of the page area is dropped; at most 6 windows are read, largest first.

**Crop.** The window grown by 15% of its width on the left and right and 15% of its height at the top and bottom, clipped to the page, is cut from the 8-bit gray page, scaled so that its long side is 512 pixels (the detector's own resize: gamma-space, `Auto` filter, as for pages), padded right and bottom with white to a multiple of 32, normalized as the model's `input` says, and run like a page. Boxes, quads and line axes come back to page pixels by the inverse of that scale and the crop's offset.

**Merge.** The refiner's lines are marked as inside a display (they take the display tilt rule). Page lines whose centre lies inside the window, or that overlap a refiner line by at least half of their own area, are dropped; the refiner's lines are added. A `display` region is added to the page for the window when none overlaps it by half.

**Tile re-read of big windows.** A readout that is small in a big window is read at a low magnification, because the whole crop is scaled to 512 pixels. A window whose crop (as above) has a long side of at least `TileMinSide` pixels is therefore also read in four overlapping tiles: squares of 0.6 of the crop's width and height starting at offset 0 and at 0.4 of the side on each axis (tile origins and sizes rounded to whole pixels), each cut from the page and read like a window crop (scaled to a long side of 512, the same score and display-region conditions). A tile line whose edge lies within 3 pixels of a cut the tile made (a tile's right or bottom edge when it starts at 0, its left or top edge when it starts at 0.4; the crop's own edges are not cuts) is partial and dropped. Of the lines that remain, any with an intersection over union of at least 0.5 with a line of the single read is the same readout and dropped; of the rest, a line with a union overlap of at least 0.5 with a larger one is dropped. The survivors are added to the page after the merge above, marked as *tile candidates*; they never remove a page line. The page reader then reads each candidate like any display line and keeps it only when the display recognizer's **raw** line confidence (the mean over the emitted characters of the largest probability of their runs; not the reporting curve, which is fitted for calibration) is at least 0.95 and the reading holds at least one digit. A tile line of which at least half of its own area lies inside a line of the single read (or inside a larger tile line) is a fragment or a repeat and is dropped too. A candidate is a *secondary* line, like a line recovered from faint text: it takes no part in the statistics that cut and crop the page's own lines (typical line height, neighbour limits, leader search, column finding, dark-ink test), and its words are left out of the scores that compare readings (weakness of a reading, angle and quarter-turn search). A dropped candidate leaves nothing on the page, not even a diagnostic. Pages whose windows are all smaller than `TileMinSide`, and pages without a window, are read as without this rule. Constants: `TileMinSide` 400, tile size 0.6, offsets 0 and 0.4, cut reach 3 px, same-readout IoU 0.5, raw confidence 0.95, digits 1.

**Page scan** (default on whenever a refiner is installed): a photo of a device is mostly not text, so the page detector finds few text lines in it and often misses or mangles the readout; the refiner is therefore also run over the page itself. The page is read as one crop and as square tiles of 0.5 of its long side, half a tile apart (the crop rule above, applied to the tile). The scan runs only on pages whose detector found at most 60 lines, at most 2 of them *wide* (at least 8 times as wide as tall) and at most 2 *tall* (at least 8 times as tall as wide, the columns of vertical text): a page of running text, a table or a form has many wide lines or many lines, a device photo almost none. A refiner line is kept when its mean text probability is at least 0.5 and its centre lies in a `display` region the refiner reports for that crop; repeats from overlapping tiles are dropped, the stronger line first. When more than 16 lines are kept the page is not a photo of a device (a receipt's columns of digits read as display lines) and the scan changes nothing. Otherwise the kept lines are merged like a window's (they take the display tilt rule; page lines overlapping one by half of their own area are dropped), and a `display` region is added for each region that holds a kept line. Constants (`DisplayRefiningDetector`): tile levels 1 and 0.5, stride 0.5, wide aspect 8, wide lines 2, page lines 60, minimum score 0.5, kept lines 16.

**Wider gate for printed text around a display.** A photo of a device often shows labels, a panel legend or a meter face next to the readout, which gives the page detector a handful of wide lines. The scan therefore also runs on pages with at most 110 lines, at most 12 wide lines and at most 2 tall lines, with one more condition: only a refiner line whose best-scoring `display` region (the one that holds its centre) covers at least 1% of the page area is kept; this is checked before the 16-line limit. A readout on a device is a visible part of the picture, while the regions the refiner reports on the text of a screenshot, a receipt or a fax are a fraction of a percent of it. Pages that pass the first gate (at most 60 lines, at most 2 wide) are scanned exactly as before, with no area condition. Constants: page lines 110, wide lines 12, tall lines 2, minimum region area 0.01.

**Text blocks are not scanned.** A page on which the page detector found at least 20 lines and at least 80% of them have the same height (within 30% of the median) is a block of running text (a receipt, a statement, a form), not a photo of a device, and is not scanned by either gate. On the dev sets no camera picture of a device met this (0 of 1,134 pages with at least 12 lines) while 36 of 40 generated receipts did. A looser share (70%, or 50% from 30 lines) skipped photos that needed the scan and lowered display recall. Constants: 20 lines, share 0.8, tolerance 0.3.

**Two cheap checks before the wider gate's scan.** The full scan is ten refiner readings (the whole page, then the tiles), which would make every screenshot and receipt pay for a display that is not there, so a page that passed only the wider gate is checked twice, and the scan is skipped when either check says there is no photo of a device:
1. *Flat page.* The share of pixels (every fourth row and column) that have the most common gray value is computed; at 0.5 or more the page is rendered or thresholded (screenshots, black-and-white scans, fax), not a camera picture, and is not scanned. On the dev sets most screenshots are above 0.5 and camera pictures at 0.43 or less (receipt and device photos mostly under 0.25); a camera picture read at an angle by the angle search has a flat fill around it, which adds a few points, so the threshold is kept clear of 0.43. Screenshots just under it fall to the second check.
2. *Quick look.* The refiner network reads the whole page once with its long side scaled to 256 pixels (512 for a window crop or a scan tile); the scan runs only when that reading reports a `display` region or finds no text line at all (a picture of an object, a dial or a panel at that size shows no line, while a document always does). A look costs about a twentieth of the scan.

A page with at most 8 lines is scanned without the quick look (it has hardly any text to be mistaken for a document), but the flat-page check applies to it. Pages that passed the first gate are scanned exactly as before. Constants: flat share 0.5, look size 256, few-lines limit 8, empty-look lines 0.

**Pages that read as documents skip the display stages.** An engine with a refiner reads every page first without the refiner, window finder and display recognizer (the page detector alone, with its angle search, exactly as an engine without them reads it). When that reading holds at least 20 words of calibrated confidence 0.9 or more, or at least 40 words of any confidence, or at least 15 confident words of which a fifth of the words at 0.5 confidence or more hold a digit (tile candidates not counted), it is the page: a receipt, a form or a statement is not a device display, and a window the finder proposes on one (a phone clock, a price column) would replace the page's own lines inside it and turn the page the angle search settles on. Any other page is read again with all the display stages, and that second reading is the page. On photographs of receipts the display stages without this rule changed the text of 55 of 250 pages and raised recall-CER from 5.4 to 8.7 on one split and from 4.7 to 10.3 on the other; with it the text is unchanged on all but the pages that read poorly to begin with. A page with a device display on it reads about 10 confident words at most, and the printed text around its readout has hardly any digits, so it goes on. Constants (20, 40, 15 and 0.2) were picked on receipt photos set apart from the pages used to check them.

## Display window finder (whole-photo proposals for the refiner)

The tile scan above finds a display by reading ten crops of the page. A *window finder* does the same job with one reading: a model of the same architecture and the same reader (`dbnet-lite-v1`, nine layout classes, no new layer types) trained on whole photographs to mark the windows of devices. When an engine has both a refiner and a finder, a page that passes the scan gates (below) is read once by the finder, and its windows go to the refiner like any other window (crop, merge and the `display` region as in the refiner section). The quick look and the tile scan do not run for that page.

**Input.** The whole page as gray, with no crop and no tiles and no rotation trial (the model was trained with quarter turns and tilt). The detector's own resize puts the long side at 512 pixels (gamma space, `Auto` filter; a smaller picture is scaled up too), the result is padded right and bottom with white to a multiple of 32 (at most 512 × 512) and normalized as the model's `input` says.

**Output.** Only the `layout` head's class 8 (`display`) is used. Cells at or above a layout threshold of 0.3 (the engine sets it when it adds the finder; the manifest's own 0.5 found slightly fewer windows) are labelled in 4-connected components on the stride-8 map, with no minimum size; each component's box is grown on every side by `0.85 × (core / 3)` pixels (core = the box's shorter side in resize pixels; 20 when the core is over 60), as for any `display` region, and divided by the resize scale. The line heads are not used. The windows are merged when they overlap by half of the smaller one (the box of both). Unlike a window of the page detector, a finder window is not dropped for covering most of the page: a close-up of a display is a display.

**When it runs.** On the pages the tile scan would have run on: the page detector found at most 60 lines, at most 2 wide and 2 tall (first gate), or at most 110 lines, 12 wide and 2 tall (wider gate), the page is not a block of running text and, for the wider gate, not flat. The finder takes the place of the quick look, so a screenshot or receipt that gets past those checks pays one reading at 512 pixels. A page with no window proposed is read as the page detector read it; the tile scan is not a fallback (`DisplayRefiningDetector.FinderFallbackScan`, off, only for measurements: on the dev sets it changed one extra line per hundred photos). Using the quick look and the tile scan beside the finder, and adding the scan's lines where the finder's windows gave none (`DisplayRefiningDetector.FinderUnion`, off, only for measurements), read fewer readouts on a pool of 1,041 real display photos than the finder alone (detection recall 58.2 % against 60.4 % at the manifest threshold) and added extra lines.

**Model.** An optional pin (`display-window-finder` in `models.json`, build property `OneOcrDisplayWindowFinderFile`; `OcrEngine.WithDisplayWindowFinder`). It needs a refiner. An engine without it reads exactly as before.

## Display recognizer (lines inside display regions)

Lines that lie in a `display` region (found by the page detector, the refiner or the window finder) are read by a second recognizer when the engine has one (`OcrEngine.WithDisplayRecognizer`; optional pin `display-recognizer` in `models.json`, build property `OneOcrDisplayRecognizerFile`); every other line goes to the ordinary recognizer, so document pages cannot change. The display model is a `crnn-v0` network with its own charset (script code `Qseg`) and a 48-pixel input height.

**Crop.** A display line is cut like any line (box plus half a line height on each side horizontally and a quarter above and below, height at least 0.85 of the page's median line height) and scaled to 48 pixels. The two margins are separate constants for display lines (`LinePreprocessor.DisplayHorizontalMargin`, `DisplayVerticalMargin`; the ordinary margins are the default). The recognizer was trained with its crop ends jittered between 0.1 and 0.8 line heights, so it is not sensitive to the exact margin; on 1,019 real photos read out of fold the default (0.5, 0.25) tied with the tighter pairs tried (0.2/0.1, 0.5/0.1) on exact lines, and a pair chosen by leave-one-source-out on detection recall scored lower on the held-out sources (57.3 %) than the default used for all of them (58.1 %), so the default stands. Another model may want other margins.

**Refiner box growth.** The refiner's boxes are grown by the model's own `text_expand` (0.6 for the shipped refiner). A smaller growth (0.4, 0.2) hands the recognizer tighter lines, but on the 1,019 real display photos it lowered detection recall (57.1 % and 42.7 % against 58.1 %), and leave-one-source-out picked 0.6 for every held-out source. `DisplayRefiningDetector.RefinerTextExpand` overrides the manifest value for measurements; it is off by default.

**Confidence.** The model's `report_calibration` curve (key `Qseg`) maps its raw line confidence to the chance that the line is exactly right. The raw confidence of this model is saturated (nearly every line above 0.9995), so the curve is fitted on page samples of real photos: an isotonic fit over the lines the engine wrote, where a line that touches no truth line counts as wrong.

**Two measured options.** The junk cut (2) is on, with raw confidence 0.7 and 4 characters; the reading fallback (1) is off. (1) *Reading fallback* (`DisplayFallback.Floor`): a display line the display recognizer reads as nothing, or with every word below a confidence floor, keeps the ordinary recognizer's reading of the same crop. The display recognizer never read a line as empty on the real photos tried, and with a floor the gain on some device types (+4 to +6 points of detection recall) was outweighed by a loss on others (meter faces: 50 to 20 %), so it is not used. (2) *Junk cut* (`DisplayFallback.JunkSingleBelow`, `JunkLabelChars`): on a page with a display region, a one-character line with raw confidence below the first value and a line with no digit and at least the second value in characters are dropped after the page is read. It removes about a sixth of the extra lines at the price of one line in a thousand of detection recall, and does not reach pages whose display is not found as a region.
