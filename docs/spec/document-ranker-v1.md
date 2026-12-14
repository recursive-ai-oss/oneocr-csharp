# Candidate outline ranker, `docrank-v1`

A small network that scores every candidate outline of one picture and picks the best. It is used by `OcrDocumentFindOptions.Ranker` and is an alternative to the verifier (`document-verifier-v1.md`): the verifier judges each candidate's crop alone, the ranker also sees the candidate's surroundings, the picture along its sides, and how far the picture's other candidates agree with it.

**Candidates.** In this order: the classical finder's best four distinct quadrilaterals (rank order); then, for each outline model in the order given (`OcrDocumentFindOptions.Model`, then `ExtraModels`), the model's outline (whatever its confidence) and the classical search seeded with it (the verifier spec's "seeded"). The i-th model takes the i-th model slot of the file's `config.sources`. A missing model output or search output is simply absent. A candidate is *usable* when the rectifier can make its crop; only usable candidates are scored and counted anywhere, and at most the first 12 usable ones are scored. `hough` rank is the candidate's index among all the classical candidates in rank order, unusable ones included.

**Sources.** `config.sources` lists the nine slots (the one-hot position): `hough`, `model-f`, `model-e`, `model-g`, `model-g384`, `guided-f`, `guided-e`, `guided-g`, `guided-g384`. The names after `model-` are labels of the model slots; they carry no meaning for the reader beyond their order. A candidate's *score* is the classical search's rank value (`hough`) or the outline's own confidence (model and guided sources); `quality` is the classical edge support, 0 to 1 (`hough` only).

**Inputs per candidate.**

1. Two 96 x 96 gray crops of the candidate, made as in the verifier spec with margins 15% (tight) and 60% (wide: the quad shows as the rectangle from 27.3% to 72.7% of the crop). A wide crop that cannot be made is all zeros. Channels-last `[96][96][2]`, channel 0 tight, channel 1 wide, each `(g / 255 - mean) / std` with mean and std from the file (0.5 each).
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

**Output.** `p = 1 / (1 + exp((l0 - l1) / temperature))` as in the verifier. `config.postprocess.threshold` is the default operating point, `thresholds.fp1` and `thresholds.fp2` the points picked on document-free pictures (about 1% and 2% of them answered); all in (0, 1), compared in float32. A picture's answer is the candidate with the highest `p` (the earlier one on a tie) if `p >= threshold`, else no document. The outline's confidence is `p`.

The reader rejects, before allocating anything sized by the file: another architecture, an input other than 2 channels of height 96, a class count other than 2, a non-positive temperature, a threshold outside (0, 1), `n_features` other than 35, a source list that is not nine distinct names, a `col_pool` or `side_pool` other than `mean` or `meanmax`, a crop stack that leaves other than one column, a strip stack that leaves other than one row, and everything the recognizer reader rejects (block counts, widths, kernels, tensor shapes, activation size).
