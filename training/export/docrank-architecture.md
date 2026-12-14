# docrank-v1: the candidate ranker's input, features and network (implementation contract)

Architecture `docrank-v1` (container v1). It scores every candidate outline of one picture; the picture's answer is the best-scored candidate,
kept when its probability reaches `config.postprocess.threshold`, else none. It replaces the verifier's per-candidate crop score and keeps the
verifier's layer types: convolution (batch norm folded at export), ReLU, max-pool, a mean (and max) over columns, linear, softmax. No new kernel.

All geometry is in picture pixels with corners clockwise (y down); `w`, `h` are the picture's size; `diag = sqrt(w^2 + h^2)`. A candidate is
usable when the library's `DocumentCrop` can make its crop (the candidates without a crop never reach the ranker and are not counted anywhere).
Candidates are held in the order the finder produced them: the classical top 4 in rank order, then, for each outline model in the order
`f, e, g, g384`, the model's outline and the classical search seeded with it ("guided"). A missing model or search output is simply absent.
At most 12 candidates are scored (the first 12 usable ones).

## Sources

`config.sources` lists the nine slots (index = one-hot position): `hough`, `model-f`, `model-e`, `model-g`, `model-g384`, `guided-f`, `guided-e`,
`guided-g`, `guided-g384`. A source name is its slot; a candidate whose source is not in the list (another model installed) is not scored.
A candidate's *score* is the classical search's rank value (`hough`) or the outline's own confidence (model and guided sources); `hough_quality`
is the classical edge support (0..1) and is defined for `hough` only.

## Network inputs (per candidate)

1. **Tight crop** (existing `DocumentCrop.Make`, margin 0.15) and **wide crop** (same call, margin 0.6): 96 x 96 gray, `(g/255 - 0.5)/0.5`,
   stacked as two channels (channel 0 tight, channel 1 wide), CHW. The wide crop shows the quad as the rectangle from 27.3% to 72.7% of the crop.
2. **Strips**: `DocumentStrips.Make(work, outline, w, h)` (in the u198 tree), 4 x 24 x 96 uint8, normalised `(g/255 - 0.5)/0.5`. `work` is the finder's
   work image (gray = `(77 R + 150 G + 29 B)/256` of the box-averaged work pixels, bilinear sampling with the edge pixel repeated, rounded
   half up, clamped to 0..255). Side k runs from corner k to corner k+1; row r (0..23) samples across at offset `-0.06 diag + (r + 0.5) * 0.12 diag / 24`
   along the side's inward normal (sign by the shoelace orientation), column c at `t = (c + 0.5) / 96` along the side.
3. **Feature vector** (`config.n_features` floats, below), float32.

## Feature vector

`d(i, j)` = the worst corner distance between candidates i and j as a share of `diag`, smallest over the four cyclic corner alignments.
`others(i)` = the other usable candidates of the picture. Index: definition.

| index | definition |
|---|---|
| 0-8 | one-hot source slot |
| 9 | `min(hough rank, 3) / 3` for `hough` (rank = index among all the classical candidates in rank order, unusable ones included), else 0 |
| 10 | `hough_quality` (0 for other sources) |
| 11 | score (0 when absent) |
| 12 | `min(1, area / (w h))`, area by the shoelace formula |
| 13 | `clamp(ln(aspect), -2, 2) / 2`, aspect as the rectifier estimates it (`DocumentCrop` out value) |
| 14, 15 | centroid `x / w - 0.5`, `y / h - 0.5` (mean of the four corners) |
| 16 | `4 * clamp(min over corners of min(x, w - x, y, h - y) / diag, -0.25, 0.25)` |
| 17 | `n / 12`, n = number of usable candidates |
| 18, 19, 20 | `min(1, (count of others with d <= t) / 8)` for t = 0.02, 0.05, 0.10 |
| 21 | (number of distinct families among others with `d <= 0.03`) / 3; families: hough, model (`model-*`), guided (`guided-*`) |
| 22 | 1 if no usable `hough` candidate of rank 0; 0 if this is it; else `5 * min(0.2, d(i, hough rank 0))` |
| 23 | 1 if no usable `model-f`; 0 if this is it; else `5 * min(0.2, d(i, model-f))` |
| 24 | shortest side / longest side |
| 25 | `min(1.5, max(|ln(s0/s2)|, |ln(s1/s3)|)) / 1.5` (s_k = length of side k, opposite-side mismatch) |
| 26 | `min(1, max_k |angle_k - pi/2| / (pi/2))` (interior angles at the four corners) |
| 27 | `min(1, mean_k |angle_k - pi/2| / (pi/2))` |
| 28, 29 | `min angle / pi`, `max angle / pi` |
| 30 | `min(1, max(p(side0, side2), p(side1, side3)))`, `p(u, v) = acos(min(1, |u.v| / (|u||v|))) / (pi/2)` (non-parallelism of opposite sides) |
| 31 | `min(1, area / max(area of the others with d <= 0.10 and own area))`; 0 when it has no such other |
| 32 | `clamp(area / mean area of those others, 0.5, 1.5) - 1`; 0 when none |
| 33 | share of those others with a larger area; 0 when none |
| 34 | mean d to those others / 0.10; 0 when none |

## Network

Strip trunk (when `config.use_strips`): each of the four strips (1 x 24 x 96) goes through `config.strip_conv` (convolution + ReLU [+ max-pool]),
reaching 1 row; then over the columns the mean and, with `col_pool: meanmax`, the max (concatenated, mean first); over the four sides the mean
and, with `side_pool: meanmax`, the max (mean first). Crop trunk (when `config.use_crops`): `config.conv` on the 2-channel crop, 5 pooled blocks
and an unpadded last convolution to 1 x 1, the mean over the one column (96 -> 3 -> 1). Then `concat(strip vector, crop vector, features)` ->
`fc1` (+ReLU) -> `fc2` (2 classes; class 1 = document). `p = softmax(logits)[1]` in float32. Tensor names: `strip.<i>.weight/bias`,
`conv.<i>.weight/bias`, `fc1.*`, `fc2.*`.

## docrank 0.1.0 (configs/docrank-v2.yaml)

451,026 parameters, 0.90 MB fp16, 3.2 ms per candidate on one torch CPU thread (crop trunk, strip trunk and feature MLP). Trained from random
initialisation on the dumps of rf4 train (and its document-free pictures), MIDV-2020 train types, SmartDoc 2015 frames, generated document-free
pictures and synthetic and pale synthetic scenes (labels: the datasets' own quads and the generators' exact corners; correct = worst corner within
2% of the diagonal, 4% for the polygon-fitted rf4 quads with 4-7% ignored), 6000 steps of 96 pictures, per-candidate cross entropy plus a listwise
term, EMA weights. The step (5000) is the best on rf4 dev by `fp2 s2 + fp2 s5 / 2 + fp1 s2`; thresholds are picked on rf4 dev_neg with the
fp16-rounded weights (`config.postprocess.thresholds`: fp1 0.9706, fp2 0.8089; the default is fp2).

rf4 dev (819 document pictures; dev_neg 426), the same candidate pool (Hough top 4, four outline models, four seeded searches) for both rows;
s1/s2/s5 = share within 1/2/5% of the diagonal, false = document-free pictures answered:

| chooser | operating point | s1 | s2 | s5 | false |
|---|---|---|---|---|---|
| perfect chooser | - | 53.5 | 70.8 | 85.7 | - |
| docverify 0.1.0 | fp1 | 33.2 | 46.2 | 55.2 | 4 |
| docrank 0.1.0 | fp1 | 35.8 | 48.2 | 57.8 | 4 |
| docverify 0.1.0 | fp2 | 34.7 | 48.8 | 58.7 | 8 |
| docrank 0.1.0 | fp2 | 38.0 | 52.0 | 64.2 | 8 |

Regenerate the fixtures (four real dev and dev_neg candidates, each layer's float32 output, the float64 floor <= 3.1e-6) with
`uv run python -m export.docrank fixtures --model docrank-0.1.0.onm --config configs/docrank-v2.yaml --out testdata/parity/docrank-v1 --n 4`.

## docrank 0.1.1 (configs/docrank-v3b.yaml)

Same architecture, inputs and features as 0.1.0 (no runtime change; only the weights, thresholds and parity fixtures differ). Trained like 0.1.0 with
pale and tilted pictures drawn more often (rf4 pale x3 and tilt x1.5, MIDV weight 2 and tilt x2, synthetic tilt x1.5, pale synthetic weight 2) and with the
candidates of pictures cut by the frame edge removed from the loss (no candidate can match corners outside the frame). Step 4500, selected on the same
dev criterion. `config.postprocess.thresholds`: fp1 0.9060, fp2 0.7730 (0.1.0: 0.9706 / 0.8089), picked on rf4 dev_neg with the fp16-rounded weights.
On the same candidate pool: rf4 dev fp2 s1/s2/s5 37.7/52.6/63.7 (0.1.0: 38.0/52.0/64.2), fp1 37.0/51.2/61.3 (35.8/48.2/57.8), false 8 / 4 as before.
The parity fixtures in `testdata/parity/docrank-v1` were regenerated for these weights.
Regenerate: `uv run python -m export.docrank fixtures --model docrank-0.1.1.onm --config configs/docrank-v3b.yaml --out testdata/parity/docrank-v1 --n 4`.
Slice analysis tools: `train.docrank_slices` (pale / tilt / hidden groups, candidate recall next to the choice), `train.docrank_recall`, `train.docrank_compare`.


## docrank-v1 with the pale source (docrank 0.2.0): contract changes

The network, crops, strips and layer types are unchanged. Only the candidate list and the feature vector grow:

- **Sources:** `config.sources` has ten slots, the nine above plus `pale` (the classical pale-sheet candidates, `DocumentOutlineFinder.PaleCandidates`).
  `config.source_feature` gives the feature index of each slot's one-hot: slots 0-8 keep indices 0-8, `pale` is **index 35**, so features 9-34 keep their
  meaning and `config.n_features` is 36. A model whose `n_features` is 35 (0.1.x) ignores index 35 and does not know the source.
- **Candidate list** (`config.candidates`: `max` 16, `pale_keep` 8, `pale_last` true): the usable candidates in the 0.1.x order (classical top 4, then each
  model's outline and its guided search; at most 12), followed by the usable pale candidates in the order the pale source returns them, at most 8;
  at most 16 candidates in all, so the pale ones fill what the other sources leave of the 16.
- **Feature changes:** 17 is `n / 12` with n up to 16 (not clamped); 21 is `min(1, families / 3)` where `pale` is a fourth family; 18-20 and 22-34 are
  computed over the whole list, pale candidates included. 9 and 10 stay 0 for `pale`, 11 is the pale candidate's own rank value.
- **Training reads the dump as the runtime will:** `rectify cands --pale N` dumps (N = 4 per pass, up to 8 pale rows a picture), reordered as above.

Thresholds are picked on rf4 dev_neg read with this list. A runtime that gives the 0.1.x list (no pale candidates) to a 0.2.x model gets a
weaker ranker but the same feature meanings.

### docrank 0.2.0 (configs/docrank-v5.yaml)

451,090 parameters, 0.90 MB fp16, 3.4 ms per candidate on one torch CPU thread. Trained from random initialisation on the 0.1.1 sets plus the pale
candidates of every picture and 1,500 clean easy pictures (`gen.outline_easy`: one fully visible, light sheet, card or receipt on a flat darker surface,
from a third of the frame to nearly full frame, tilt 0 or within 12 degrees, light camera chain; exact corners; train seed 8101, held-out val seed 8201,
300 pictures, candidates dumped by the library's own `rectify cands --pale 4`, so crops match the runtime). 6000 steps, step 4000 selected on
rf4 dev only (`fp2 s2 + fp2 s5 / 2 + fp1 s2`, minus three times any shortfall of the easy slice under 98% at fp2).
Thresholds (fp16 weights, rf4 dev_neg): fp1 0.9443, fp2 0.8403 (default fp2).

rf4 dev (819 pictures; 426 document-free), s1/s2/s5 in % within 1/2/5% of the diagonal:

| chooser / pool | op | ceiling s2 | s1 | s2 | s5 | false | synth-easy s2 |
|---|---|---|---|---|---|---|---|
| 0.1.1, old pool (no pale source) | fp1 | 70.8 | 37.0 | 51.2 | 61.3 | 4 | 96.7 |
| 0.1.1, old pool | fp2 | 70.8 | 37.7 | 52.6 | 63.7 | 8 | 98.0 |
| 0.1.1, new pool (pale rows present, source unknown to it) | fp2 | 70.7 | 36.3 | 51.2 | 64.3 | 8 | 94.3 |
| 0.2.0 recipe, old list (pale source dropped) | fp2 | 70.8 | 37.1 | 50.7 | 62.5 | 8 | 98.7 |
| 0.2.0, new pool | fp1 | 74.4 | 35.9 | 50.1 | 60.4 | 4 | 96.7 |
| 0.2.0, new pool | fp2 | 74.4 | 37.5 | 52.7 | 65.1 | 8 | 99.0 |

The pale source lifts the ceiling by 3.6 points (s5 85.7 to 90.7) but the ranker turns little of it into answers: pale pictures 34.0 to 36.1 accepted
(argmax 39.5 to 42.9, ceiling 51.0 to 55.8), tilt>10 75.3 to 74.7. Easy pictures that 0.1.1 lost completely (a letter at 66% of the frame, a receipt at 58%)
are now found by pale candidates. Regenerate the fixtures (dev, dev_neg and easy candidates, floor <= 3.0e-6):
`uv run python -m export.docrank fixtures --model docrank-0.2.0.onm --config configs/docrank-v5.yaml --out testdata/parity/docrank-v1-pale --n 9`.
Tools: `train.docrank_ceiling` (candidate-list rules), `train.docrank_easy` (which easy pictures are missed and why), `--rank MAX,PALE,LAST` on `train.docrank table`.
