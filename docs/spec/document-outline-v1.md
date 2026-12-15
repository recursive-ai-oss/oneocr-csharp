# Document outline model `docoutline-v1`

Status: implemented (reader, forward pass, corner extraction and the combination with the classical finder). A small fully convolutional network that finds the outline of one card, receipt or sheet lying in a photo: a region map, a corner map with offsets and a presence score. It uses only layer types the page detector already runs ([detector-v0.md](detector-v0.md)), so it needs no new kernel: the first convolution (three colour channels) is a matrix product over its 27 taps. The container envelope is [model-container-v1.md](model-container-v1.md); the operation order is [numerics.md](numerics.md). The corners it returns feed the same rectification as the classical finder (`OcrDocuments`), so everything after the four corners is unchanged.

The idea follows the segmentation-plus-corner-heatmap approach of keypoint and corner detectors (a per-pixel region mask for the document, a peak map for its corners with a sub-cell offset) with the lightweight encoder and the top-down merge of the page detector (Liao et al., "Real-time Scene Text Detection with Differentiable Binarization", AAAI 2020, for the backbone shape). No outputs of any other document scanner are used as targets.

## Outputs

For a canvas of `S x S` pixels (`S` = `config.canvas`, a multiple of 32; 320 in the first model) and stride 4 (`G = S / 4` cells per side):

| output | shape | meaning |
|---|---|---|
| `seg` | [1, G, G] | logit that the cell is inside the document |
| `corner` | [1, G, G] | logit that a document corner lies in the cell (any of the four) |
| `offset` | [2, G, G] | where the corner lies inside the cell, `(dx, dy)` in cells from the cell's centre; valid where `corner` is high |
| `present` | [1] | logit that the picture holds a document that the outline describes (0 for a picture with no document) |

Targets, for the trainer (the exporter and the loader do not use them): `seg` is the filled truth quadrilateral rasterised on the cell grid (a cell is inside when its centre is); `corner` is 1 in the cell that contains each truth corner (a Gaussian of sigma 1 cell is allowed as the soft target) and 0 elsewhere; `offset` is the truth corner minus the cell centre, in cells, trained only at corner cells; `present` is 1 when the picture has a document. A corner outside the picture but inside the canvas margin (below) is a valid corner. Corners beyond the margin are clipped to the canvas border cell for `corner` and `offset` and the quadrilateral is clipped for `seg`.

## Pre-processing

1. Keep the three colour channels (the model is trained on 8-bit RGB; a grayscale picture is replicated; alpha is dropped by compositing over white).
2. Scale so the long side is `canvas - 2 * margin` pixels, `s = (canvas - 2 * margin) / max(w, h)`, each side `max(1, round_half_even(side * s))`, resampled with the imaging library's automatic filter in gamma-encoded values (as the detector). `margin` is `config.margin` (16 in the first model).
3. Place the scaled picture at the canvas centre, `x0 = (canvas - w') / 2`, `y0 = (canvas - h') / 2` (integer division). The rest of the canvas is the neutral value `0.5` before normalisation (so exactly 0 after it). The margin lets a corner lie a little outside the picture.
4. Each channel of a pixel `p` becomes `(p / 255 - mean) / std` in fp32 with the manifest's `input.mean` and `input.std` (0.5 and 0.5), channel order R, G, B. Tensor layout `[3, canvas, canvas]`.

Mapping a canvas point `(u, v)` (pixels, may be fractional) back to the picture: `x = (u - x0) / sx`, `y = (v - y0) / sy`, with `sx = w' / w` and `sy = h' / h` the exact scale of each axis (the side lengths are rounded, so the two differ slightly from `s`; one pixel of rounding on a 288 pixel side is 0.35%, more than the corner tolerance allows to ignore). A picture whose long side exceeds twice the scaled side is first averaged down by a whole factor in strips (rounded half up), then resampled; the factor is part of the mapping.

## Layer graph

Notation, folding and ReLU placement exactly as in `dbnet-lite-v0` (`conv(k, s, g)` is a *k* x *k* convolution with stride *s*, *g* groups, zero padding `k / 2`, bias, batch norm folded in, ReLU unless noted; `DW(cin, cout, s)` is `dw` = `conv(3, s, g = cin)` then `pw` = `conv(1, 1, 1)`). Tensor names `<path>.weight`, `<path>.bias`, weights `[cout, cin / g, kh, kw]`. The first model: `widths = [24, 48, 96, 192]`, `depths = [1, 2, 2, 2]`, `fpn = 64`, `head = 48`.

| step | operation | tensors |
|---|---|---|
| `stem` | `conv(3, 2)`, 3 to `stem` channels (`stem` = 16). Weights `[stem, 3, 3, 3]`; as a matrix product the taps are in (ky, kx, channel) order, 27 taps padded with zeros to 32, so every output is the library's 16-lane dot product of 32 | `stem` |
| `stage<i>.<j>` (i = 0..3, j < depths[i]) | `DW(cin, widths[i], 2 if j = 0 else 1)`; stage outputs are at strides 4, 8, 16, 32 | `stage<i>.<j>.dw`, `.pw` |
| `lat<i>` | `conv(1, 1)`, `widths[i]` to `fpn`, no ReLU, on the stage-*i* output | `lat<i>` |
| top-down | `p16 = lat2 + up2(lat3)`; `p8 = DW(fpn, fpn)(lat1 + up2(p16))`; `p4 = DW(fpn, fpn)(lat0 + up2(p8))`. `up2` repeats each value in a 2 x 2 block | `smooth8`, `smooth4` |
| trunk | `DW(fpn, head)(p4)` | `trunk` |
| heads | `seg = conv(1, 1)` `head` to 1, `corner = conv(1, 1)` `head` to 1, `offset = conv(1, 1)` `head` to 2, all no ReLU | `seg_out`, `corner_out`, `offset_out` |
| `present` | global average of the stage-3 output over its cells, then linear `widths[3]` to 1 | `present.weight`, `present.bias` |

The global average is a left-to-right float32 sum per channel divided by the cell count, as in `script-id-v0`. Every layer type (conv with any group count, 1 x 1, nearest `up2`, add, ReLU, global average, linear) exists in the detector kernels; nothing else may be used. The model is meant to cost at most about 0.2 GMACs and 1 MB at fp16 at 320 x 320 (the first model: well under that).

## Container members

`architecture` `docoutline-v1`, `name` `document-outline`. `input` is `{"height": S, "channels": 3, "mean": 0.5, "std": 0.5, "invert": false}` (the canvas is square, so `height` is also the width). `charset` is empty (the container envelope requires the member; a reader of this architecture accepts the empty list and ignores `scripts`). `config`, all integers: `canvas`, `margin`, `stem`, `widths` (4), `depths` (4), `fpn`, `head`. Optional `config.postprocess`: `seg_threshold` (default 0.5), `corner_threshold` (default 0.3), `present_threshold` (default 0.5), `min_area` (default 0.01), `gate` (default 0.5), all probabilities or fractions in (0, 1). `gate` is the least confidence (step 8) at which the model's outline counts as usable in the guided search below; the producer of a model picks it on real pictures that are in no evaluation set, so that about 1-2% of document-free pictures get an outline. `calibration` is required by the envelope and may carry no curve (`{"raw": "word-mean-max-run", "scripts": {}}`, the placeholder the first models ship). A curve, when there is one, has the single key `Qdoc` (a private-use script code; knots over raw confidence in [0, 1]); without it the raw confidence is reported.

Any canvas that is a multiple of 32 within that range is accepted: 320 and 384 are both in use, and a model states its own canvas and margin.

A reader rejects, before allocating anything sized by the file: a canvas that is not a multiple of 32, below 64 or above `OcrLimits.MaxOutlineCanvas` (default 1024, checked on the manifest's `input.height` already when the container is parsed); a margin that is negative or at least `canvas / 4`; widths or `fpn` or `head` above `MaxLayerWidth`; depths above 8; any missing or extra tensor, or a tensor whose shape differs from the graph above. Activations at the stem are `stem x (S/2)^2` values and are checked against `MaxActivationElements`.

## Post-processing (corner extraction)

All arithmetic is float32 with the library's own `exp` (sigmoid `1 / (1 + exp(-x))`) and fixed evaluation order; the polygon steps use integers or double precision in a fixed loop order, so the result is identical on every path and degree.

1. **Presence.** `pPresent = sigmoid(present)`. Below `present_threshold` the answer is "no document".
2. **Region.** Cells whose `sigmoid(seg)` exceeds `t = seg_threshold` are on (the comparison is on probabilities, so no logarithm of a constant enters). Label 4-connected components in row-major order of their first cell. A component's mass is the sum of `sigmoid(seg)` over its cells. The winner is the component of greatest mass (first on a tie); a mass below `min_area * G * G` is no document. Only the winner is used. (The model describes one document per picture.)
3. **Hull.** Take the four corner points of every cell of the winner in canvas pixels (`4 * col`, `4 * row`, with the +4 sides) and build the convex hull with Andrew's monotone chain in integer arithmetic (collinear points dropped).
4. **Four vertices.** While the hull has more than 4 vertices, remove the vertex whose removal adds the least area to the polygon (the triangle formed with its two neighbours; first vertex in hull order on a tie), as in Visvalingam and Whyatt (1993). A hull with fewer than 4 vertices is no document. The four remaining vertices are the *region quad*.
5. **Corner peaks.** A cell is a peak when `sigmoid(corner)` exceeds `c = corner_threshold` and its logit is greater than or equal to its eight neighbours (strictly greater than the neighbours before it in row-major order, so plateaus give one peak). The peak's position is the cell centre plus its `offset`, clamped to within one cell of the cell; its weight is `sigmoid(corner)`.
6. **Snap.** Each region-quad vertex takes the position of the heaviest peak within `0.06 * canvas` of it (nearest on a tie in weight, then row-major); a peak serves only one vertex (vertices claim peaks in descending order of the best available weight). A vertex with no peak within that radius keeps its region position and counts as unsupported.
7. **Order and map back.** The four points are mapped back to picture pixels and ordered by the library's quad ordering (clockwise from the top-left of the document as it stands in the picture, the first side the one closest to horizontal). A quad that is not convex, or whose area is below `min_area` of the canvas, is no document.
8. **Confidence.** `raw = pPresent * meanSeg * (0.5 + 0.5 * meanSupport)`, where `meanSeg` is the mean `sigmoid(seg)` over the winner's cells and `meanSupport` is the mean over the four vertices of the snapped peak's weight (0 for an unsupported vertex). The reported confidence is `raw` through the calibration curve when the manifest has one.

The finder reports `OcrDocumentQuad.Confidence` from this value; the caller's `MinConfidence` applies as for the classical finder.

With a candidate ranker (`document-ranker-v1.md`) the models are not used one by one: each model's outline, whatever its confidence, and the classical search seeded with it are candidates, and the ranker picks. This is what runs by default when the models package carries the models and the ranker; with neither given and none shipped, the classical finder alone runs, exactly as before.

## Use in the library

`OcrDocumentFindOptions.Model` (and `OcrOptions.DocumentOutlineModel` for template reads) names a model. With a model and no ranker the search is **guided** (the rule is the library's, set by measurement on real photos, and may change without a format change):

1. The model runs on the picture. Its outline is *usable* when its confidence is at least `config.postprocess.gate` (0.5 when absent).
2. A picture whose outline is not usable is "no document" (the model's presence head alone separated documents from look-alike scenes no better than the classical finder did on the real-photo set, so it is not used on its own).
3. Otherwise the classical search runs on the picture's lines, with the model's outline as one more candidate: each side of it is first moved, both ends independently along its normal by at most 5% of the picture's diagonal, to where edge pixels square to the side are most numerous and strongest along it, and the corners are where neighbouring sides meet. The candidate competes with the quadrilaterals the search builds from the picture's strongest lines under the same ranking (colour step across the sides, with a weight for area), and the best wins. The reported confidence is that ranking's support value.

A picture that is already a full-frame document (the outline would cover the whole picture) gives no outline, as before.

## Pale-sheet candidates

A sheet of pale paper on a pale surface steps by only a few levels across its border: below the edge threshold and the side scoring of the classical search, and the print inside the sheet out-votes its silhouette in the line vote. `DocumentOutlineFinder.PaleCandidates` runs the classical candidate search (`Candidates`: Hough lines, convex quadrilaterals, side scoring, refit) again on two re-expressions of the working picture and returns the distinct outlines (a corner pair more than 3% of the diagonal apart), at most four from each pass:

1. Both passes first convert R, G, B to luma `0.299 R + 0.587 G + 0.114 B` and two opponent channels `128 + R - G` and `128 + (R + G) / 2 - B` (float, evaluated in that order), then smooth each channel with a box filter of half-width 2 applied twice (separable, border pixels repeated, running sums in double, divided by `2r + 1`, rounded to float).
2. Pass 1 equalises each channel's histogram: 256 bins over the value truncated to 0..255, `table[i] = 255 (cdf(i) - count(first occupied bin)) / (n - count(first occupied bin))` (0 below the first occupied bin), interpolated linearly between bins.
3. Pass 2 normalises each channel by its local contrast: `128 + 64 (x - mean) / (sqrt(variance) + 3)` clamped to 0..255, where mean and variance are box filters of half-width 16 (variance of `x - mean`).

The three channels take the place of R, G and B in the edge, line and scoring steps unchanged; the quality and rank of these candidates refer to the re-expressed picture, so they are comparable to each other, not to those of the plain search. Only float and double arithmetic without fused multiply-add and a fixed summation order is used, so the candidates are identical on every platform and degree. The source is a candidate generator for the ranker (it adds candidates, never removes any); no public option selects it.

## Input planes (input contract 1)

A model may take planes beside the three colour channels. The plain model above is unchanged and is the default. A model that takes planes says so in its manifest: `input.planes` is a list of names, always starting with `"rgb"`, then `"pale"` and `"hough"` as wanted, in that order and without repeats; `input.channels` is the total (3, plus 6 for `pale`, plus 1 for `hough`), `input.contract` is `1`. A reader rejects any other list or a `channels` that disagrees. The stem convolution then has `9 x channels` taps (still in (ky, kx, channel) order, channel order as below, zero-padded to a multiple of 16), and its weight is `[stem, channels, 3, 3]`.

All planes are computed on the picture as placed on the canvas (steps 1-3 of pre-processing, so after the resize, with the canvas size and margin of the model), are stored as 8-bit integers `q` in `[0, 255]`, and are laid out `[plane][canvas][canvas]` (the forward pass reads them channel-last). Training uses exactly these bytes (the bench command `rectify planes` writes them); there is no second implementation. Plane order:

| plane | content | outside the placed picture |
|---|---|---|
| 0, 1, 2 | R, G, B of the placed picture | 128 |
| 3, 4, 5 | pale pass 1: luma, red-minus-green, blue-opponent, smoothed and histogram-equalised | 128 |
| 6, 7, 8 | pale pass 2: the same three channels, smoothed and locally contrast-normalised | 128 |
| 9 (or 3 without `pale`) | Hough line map | 0 |

The two pale passes are exactly the re-expressions of "Pale-sheet candidates" below, applied to the placed picture alone (its `w' x h'` pixels as the working picture with factor 1, so the equalisation histogram and the box filters never see the neutral surround, and the box filters repeat the picture's border pixels, not the canvas surround). Each result channel `v` (a float in 0..255) is stored as `q = clamp(round_half_even(v), 0, 255)`.

**Hough line map.** On the same placed picture (as working picture, factor 1; pictures narrower or shorter than 3 pixels, or with fewer than 50 edge pixels, give an empty plane) the classical search's edge step and Hough accumulator run unchanged (`Edges.Compute`, `HoughLines`). The `n = min(16, topCount)` first lines of its list are drawn, `topCount` being the lines it keeps with at most 6 per direction, which come first and are sorted by votes, then angle, then offset. Line `k` with `votes_k` has weight `a_k = votes_k / votes_0`. Its equation is `x cos t + y sin t = rho` in picture pixel-centre coordinates measured from the picture centre. For canvas pixel `(u, v)` the distance is `d = | (u cos t + v sin t) + (0.5 - x0 - w'/2) cos t + (0.5 - y0 - h'/2) sin t - rho |` (double precision, evaluated in this order; `x0`, `y0` the placement, `cos t` and `sin t` the library's own series values, `Line.Cos`, `Line.Sin`). The line is drawn across the whole canvas, margin and surround included, as a tent of half-width 1.5 canvas pixels: `q_k = round_half_even(255 a_k (1 - d / 1.5))` where `d < 1.5`, and the plane holds the maximum over the lines (0 where no line reaches). So a line of full weight reaches 170 to 255 depending on where it falls between pixel centres, and fainter lines scale down.

**Tensor values.** The forward pass takes, for planes 0 to 8, `(q / 255 - mean) / std` (the manifest's `mean` and `std`) and for the Hough plane `q / 255`. A model with planes has a placed-picture background of `q = 128` in its colour planes, not the exact 0.5 of the plain model; inside the picture the colour channels equal the plain model's.

Arithmetic is float and double without fused multiply-add in the order stated, followed by one rounding to a whole level, so the bytes are identical on every kernel path, platform and degree (the image resize is the imaging library's single-threaded `PixelResizer`, bit-identical across paths). `rectify planes --set DIR --out DIR [--folder 1] [--canvas 320] [--margin 16] [--planes pale,hough]` writes `planes.u8`, `index.jsonl` (position, id, size, placement, truth corners in picture pixels, SHA-256 of each picture's block) and `planes.json`.

## Tolerances

Per-layer PyTorch parity as for the detector (`numerics.md`): the C# fp32 error against a float64 reference stays within 2x PyTorch's own fp32 error plus an absolute floor of `8e-6` (and a relative term of `1e-5`). On the exported model (candidate b, all four kernel paths, identical bits) the largest difference from PyTorch is between 1.06 and 1.84 times PyTorch's own recorded fp32 error for every layer except `present` (5.7e-6 against a 1.0e-6 recorded error: a single logit, inside the allowance). Corner extraction is deterministic code, tested bit-equal across paths and degrees, and against the reference implementation on the exported maps.
