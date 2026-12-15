# Candidate outline ranker, `docrank-v1`

A small network that scores every candidate outline of one picture and picks the best. It is used by `OcrDocumentFindOptions.Ranker` and, with the outline models it was trained with, is the default search when the models package carries them (see "Use in the library"). It judges each candidate from its crops, the picture along its sides and how far the picture's other candidates agree with it.

**Candidates.** In this order: the classical finder's best four distinct quadrilaterals (rank order; distinct means some corner pair is more than 3% of the picture's diagonal apart, and each is refitted to the edge pixels like the search's winner); then, for each outline model in the order given (`OcrDocumentFindOptions.Model`, then `ExtraModels`), the model's outline (whatever its confidence) and the classical search seeded with it (the model's sides moved to the nearest strong edges at the search's working size). The i-th model takes the i-th model slot of the file's `config.sources`. A missing model output or search output is simply absent. A candidate is *usable* when the rectifier can make its crop; only usable candidates are scored and counted anywhere, and at most the first 12 usable ones are scored (a file with the pale source adds up to eight more, see the last section). `hough` rank is the candidate's index among all the classical candidates in rank order, unusable ones included.

**Sources.** `config.sources` lists the nine slots (the one-hot position): `hough`, `model-f`, `model-e`, `model-g`, `model-g384`, `guided-f`, `guided-e`, `guided-g`, `guided-g384`. The names after `model-` are labels of the model slots; they carry no meaning for the reader beyond their order. A candidate's *score* is the classical search's rank value (`hough`) or the outline's own confidence (model and guided sources); `quality` is the classical edge support, 0 to 1 (`hough` only).

**Inputs per candidate.**

1. Two 96 x 96 gray crops of the candidate, made as follows with margins 15% (tight: the quad shows as the rectangle from 11.5% to 88.5% of the crop) and 60% (wide: from 27.3% to 72.7%). The quad is straightened as the library's rectifier does it (aspect ratio estimated), after being widened by the margin of its width and height on every side in the straightened frame; the straightened picture is made at no more than 192 x 192 pixels in area (the widened quad's size is scaled down to that bound) with bilinear sampling and the nearest edge pixel outside the picture; gray = `(77 R + 150 G + 29 B + 128) >> 8`; resized to 96 x 96 with the automatic filter in gamma space. A candidate whose corners do not make a usable outline has no crop and is not scored. A wide crop that cannot be made is all zeros. Channels-last `[96][96][2]`, channel 0 tight, channel 1 wide, each `(g / 255 - mean) / std` with mean and std from the file (0.5 each).
2. Four edge strips, 4 x 24 x 96 gray. The search's working picture (the picture averaged down by a whole factor to at most 480 pixels on the long side; gray = `(77 R + 150 G + 29 B) / 256` of the averaged channels) is sampled bilinearly (edge pixels repeated). Strip k belongs to the side from corner k to corner k + 1 (corners clockwise, y down). Row r (0 to 23) lies at offset `-0.06 d + (r + 0.5) * 0.12 d / 24` along the side's inward normal (`d` the picture's diagonal in pixels; inward by the shoelace orientation), column c at `t = (c + 0.5) / 96` along the side. Sampling is in double precision without FMA, the result rounded half up and clamped to 0..255, then normalised like the crops. A picture too small for a working picture has all-zero strips.
3. 35 features, float32, computed in double precision from the corners. `w`, `h` the picture's size, `diag = sqrt(w^2 + h^2)`; `d(i, j)` the worst corner distance of candidates i and j as a share of `diag`, the smallest over the four cyclic corner alignments; `others(i)` the other usable candidates of the picture; `n` the number of usable candidates; angles and logarithms come from the library's own deterministic code (angles as `atan2(|cross|, dot)`, which equals the arc cosine of the normalised dot product).

| index | definition |
|---|---|
| 0-8 | one-hot source slot |
| 9 | `min(hough rank, 3) / 3` for `hough`, else 0 |
| 10 | `quality` (0 for other sources) |
| 11 | score (0 when absent) |
| 12 | `min(1, area / (w h))`, area by the shoelace formula |
| 13 | `clamp(ln(max(aspect, 0.001)), -2, 2) / 2`, aspect as the rectifier estimates it |
| 14, 15 | centroid `x / w - 0.5`, `y / h - 0.5` (mean of the four corners) |
| 16 | `4 * clamp(min over corners of min(x, w - x, y, h - y) / diag, -0.25, 0.25)` |
| 17 | `n / 12` |
| 18, 19, 20 | `min(1, (count of others with d <= t) / 8)` for t = 0.02, 0.05, 0.10 |
| 21 | (number of distinct families among others with `d <= 0.03`) / 3; families: `hough`, `model-*`, `guided-*` |
| 22 | 1 if no usable `hough` candidate of rank 0; 0 if this is it; else `5 * min(0.2, d(i, that candidate))` |
| 23 | the same for the first usable `model-f` |
| 24 | shortest side / longest side (each side's length plus 1e-9) |
| 25 | `min(1.5, max(abs(ln(s0 / s2)), abs(ln(s1 / s3)))) / 1.5` (s_k the length of side k) |
| 26 | `min(1, max_k abs(angle_k - pi/2) / (pi/2))` (interior angles at the four corners) |
| 27 | `min(1, mean_k abs(angle_k - pi/2) / (pi/2))` |
| 28, 29 | `min angle / pi`, `max angle / pi` |
| 30 | `min(1, max(p(side0, side2), p(side1, side3)))`, `p(u, v)` = the angle between two side directions ignoring sense, divided by `pi/2` |
| 31 | `min(1, area / max(areas of the others with d <= 0.10, own area))`; 0 when there is no such other |
| 32 | `clamp(area / mean area of those others, 0.5, 1.5) - 1`; 0 when none |
| 33 | share of those others with a larger area; 0 when none |
| 34 | mean `d` to those others / 0.10; 0 when none |

**Network.** Container architecture `docrank-v1`, `input.channels` 2, `input.height` 96, charset `<blank>, not-document, document`. `config`: `conv` (the crop trunk: blocks of the recognizers, here five 3 x 3 convolutions with padding 1, ReLU and 2 x 2 max-pool with 16, 32, 64, 96, 128 channels, then a 3 x 3 convolution without padding and 128 channels, which must leave one column), `strip_conv` (the strip trunk over a 1 x 24 x 96 strip: three pooled blocks with 16, 32, 64 channels and a 3 x 3 convolution without padding and 96 channels, which must leave one row), `use_strips`, `use_crops`, `col_pool` and `side_pool` (`mean` or `meanmax`), `hidden`, `classes` 2, `n_features` 35, `temperature`, `sources`, `postprocess`. The strip trunk runs on each side alone; over its remaining columns it takes the mean and, with `col_pool: meanmax`, the maximum (mean first); over the four sides the mean and, with `side_pool: meanmax`, the maximum (mean first), giving 4 x 96 = 384 values. The crop trunk's mean over its one column gives 128 values. The vector `concat(strip vector, crop vector, features)` goes through `fc1` (linear, ReLU) and `fc2` (linear, 2 classes). Tensors `conv.<i>.*`, `strip.<i>.*`, `fc1.*`, `fc2.*` (batch norm folded). Layer types and accumulation are the recognizers' (`numerics.md`): sums of the means are float32, left to right, divided by the count; the result is bit-identical on every kernel path and at every degree of parallelism, and so is the choice, because candidates are scored independently.

**Output.** `p = 1 / (1 + exp((l0 - l1) / temperature))` in float32 with the library's own exponential (written with the smaller exponent so small probabilities keep their precision). `config.postprocess.threshold` is the default operating point, `thresholds.fp1` and `thresholds.fp2` the points picked on document-free pictures (about 1% and 2% of them answered); all in (0, 1), compared in float32. A picture's answer is the candidate with the highest `p` (the earlier one on a tie) if `p >= threshold`, else no document. The outline's confidence is `p`.

The reader rejects, before allocating anything sized by the file: another architecture, an input other than 2 channels of height 96, a class count other than 2, a non-positive temperature, a threshold outside (0, 1), `n_features` other than 35 (36 with the pale source), a source list that is not nine distinct names (or ten with `pale`), a `source_feature` that does not give every source a distinct index in 0 to 8 or 35, an `n_features` that does not match the sources, a `candidates` list length outside 1 to 32 or a `pale_last` that is not true, a `col_pool` or `side_pool` other than `mean` or `meanmax`, a crop stack that leaves other than one column, a strip stack that leaves other than one row, and everything the recognizer reader rejects (block counts, widths, kernels, tensor shapes, activation size).

## Use in the library

`OcrDocumentFindOptions.Ranker` names a ranker; the models it is given (`Model`, then `ExtraModels`) take its model slots in order, and it needs at most as many as it has. Its probability is the outline's confidence, so `MinConfidence` does not apply. With no ranker, no model and no extra models, and `UseBundledModels` true (the default), the search uses the outline models and the ranker that ship in `RecursiveAI.OneOcr.Models` when it carries the whole set; otherwise it is the classical search exactly as before. The shipped set is listed in the package's manifest as the roles `document-outline-1` to `document-outline-4` (slot order) and `document-ranker`; replacing a model or the ranker is a change of the manifest entry and its file, nothing else. `OcrEngine.OcrDocument`, `OcrDocuments.Find` and `OcrEngine.ReadTemplate` all go through this one search, and `Ocr` and `OcrRegions` never run it. The bundled files are read and checked against their SHA-256 pins the first time a search needs them and are shared by every engine in the process.

## Operating points

The answer is always the candidate with the highest probability; only whether it is returned depends on a threshold, so a lower threshold never changes which outline comes back for a picture, only for how many pictures one does.

- **Strict** (`OcrDocumentFindMode.Strict`, the default) uses probability `0.85305` (`OcrDocumentFindOptions.StrictRankerThreshold`) with the shipped models and ranker, and the file's own threshold (`postprocess.threshold`) with a ranker the caller passes. A picture without a document almost never gets an outline.
- **Permissive** (`OcrDocumentFindMode.Permissive`) uses probability `0.03135` (`OcrDocumentFindOptions.PermissiveRankerThreshold`), or the strict one when that is lower. It returns an outline for more pictures that hold a document and for some that do not, the way a lower confidence threshold does. Both values are fixed for the shipped models and ranker, constants of the library rather than manifest keys (the shipped files are pinned). With another ranker, set `OcrDocumentFindOptions.RankerThreshold`, which wins over the mode.
- **How the two values were chosen (disclosure).** The ranker file keeps the threshold it was trained with (0.84027, for an earlier model in the fourth slot); the shipped fourth-slot model is a larger one that reads extra input planes (`input.planes`, see the outline spec), so the library's constants replace it. Each constant is the lowest probability that gave at most 1 (Strict) or at most 12 (Permissive) false outlines on 154 real pictures without a document, taken from the 370-document, 154-picture pool of real-photo sets the earlier operating points were also fixed on. Those pictures are therefore not independent evidence for the two values. On a further, untouched set of 94 documents and 45 pictures without one, Strict gave 3 false outlines in 45 pictures, and Permissive 20 of 45, against 7 of 45 for Apple Vision's document request at its confidence 0.3 on the same pictures.

- `OcrOptions.DocumentFindMode` carries the mode into template reads. It is ignored when no ranker is in use (the classical search alone has `MinConfidence`).

Pooled over all four real-photo sets we hold (464 documents, 199 pictures without one; the two values were fixed on three of the four): Strict answers 56.2% of documents within 2% of the diagonal with 4 of 199 false outlines, Permissive 63.1% with 32 of 199; Apple Vision at confidence 0.3 gives 60.1% with 23 of 199. On the 56 museum-backdrop documents Vision leads (75.0% against 69.6% for Permissive), and on pale paper (43.2% against 32.4%) and blank sheets (37.5% against 25%) it leads too. Expect somewhat worse on new pictures than on the ones the values were fixed on.

## The pale source (files from docrank 0.2.0)

A file may list a tenth source, `pale`: the outlines of `DocumentOutlineFinder.PaleCandidates` (see document-outline-v1.md, Pale-sheet candidates), at most four from each of its two passes. Three manifest keys describe it:

- `config.sources` has ten names, the nine above and `pale`; `config.source_feature` gives each source's one-hot feature index, `[0, 1, 2, 3, 4, 5, 6, 7, 8, 35]`, so features 9 to 34 keep their meaning and `n_features` is 36. Without `source_feature` the nine-source layout applies.
- `config.candidates` is `{"max": 16, "pale_keep": 8, "pale_last": true}`. The candidate list is the usable candidates in the order above (at most twelve), followed by the usable pale candidates in the order the pale search returns them, at most `pale_keep` of them, and at most `max` candidates in all, so the pale ones fill what the others leave of sixteen. Without `candidates` the list is the first twelve usable candidates and the pale search does not run.
- Features: 17 is `n / 12` with n up to 16 (not clamped); 21 is `min(1, families / 3)` with `pale` a fourth family; 18 to 20 and 22 to 34 are computed over the whole list, pale candidates included. For a pale candidate features 9 and 10 are 0 and feature 11 is the pale search's own rank value.

The file's thresholds (`postprocess.thresholds.fp1`, `fp2`; `threshold` is `fp2`) were picked on candidates listed this way. A file without the pale source behaves as before.
