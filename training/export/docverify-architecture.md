# docverify-v1: input, normalisation, output

Architecture `docverify-v1` (container v1, 0.68 MB fp16, 337,394 parameters, 36.0 MMACs, 1.9 ms per candidate on one torch CPU thread). It decides
whether a straightened candidate outline is the document. Layer types are the script identifier's: convolution (batch norm folded at export),
ReLU, max-pool, a mean over the remaining columns, linear, softmax. No new kernel.

**Input.** One candidate quad (picture pixels) cut as the library's rectifier cuts it: the quad is widened by 15% of its width and height on every
side in the straightened frame (the quad itself is the rectangle from 11.5% to 88.5% of the crop on both axes), rectified bilinearly with the
nearest edge pixel outside the picture, gray `(77 R + 150 G + 29 B + 128) >> 8`, resized to 96 x 96 with the `Auto` filter in gamma space.
Channel 0 is `(g / 255 - 0.5) / 0.5`. Channel 1 (`config.aspect_channel`, true in 0.1.0) is a constant plane `clamp(ln(w / h), -2, 2) / 2` where
`w / h` is the straightened quad's aspect ratio as the rectifier estimates it (the `aspect` value of the candidate files). Tensor layout CHW.

**Network.** `config.conv`: five blocks of 3x3 convolution (padding 1) + ReLU + 2x2 max-pool with 16, 32, 64, 96, 128 channels (96 -> 3), then
a 3x3 convolution without padding (128 channels, 3x3 -> 1x1) + ReLU, then the mean over the one column, then `fc` (128 -> 2). Tensor names
`conv.<i>.weight/bias` (outputs, inputs, kh, kw), `fc.weight/bias`. Logits are `[not-document, document]`.

**Output.** `p = softmax(logits)[1]` (`config.temperature` is 1.0). A picture's answer is the candidate with the highest `p` among the classical
top 4 and the model outline; it is a document when `p >= config.postprocess.threshold`, else none. `config.postprocess.thresholds` holds both
operating points picked on rf4 dev_neg: `fp1` (at most 1% of 426 document-free pictures answered) and `fp2` (at most 2%); the default is `fp2`.
The probabilities are very peaked (the thresholds are 0.025 and 0.006), so evaluate them in float32 as exported.

**Parity.** `testdata/parity/docverify-v1`: 6 real rf4 dev candidates (crop as uint8, input, every layer, probabilities); fp32 vs fp64 floor
<= 3.1e-6 on every layer. Regenerate with `uv run python -m export.docverify fixtures` (the model file is not committed).

**Labels and data.** A candidate is a positive when its worst corner is within 2% of the picture diagonal of the dataset's own quad
(candidates of document-free pictures are negatives): rf4 train (Roboflow and Kaggle document projects), MIDV-2020 train types, synthetic scenes
and pale synthetic scenes. Selection on rf4 dev and dev_neg only; evaluation sets are never read.

## docverify 0.2.0 (same architecture, retrained)

Same network and container (`architecture` `docverify-v1`, no aspect plane, 337,250 parameters, 0.68 MB, 34.7 MMACs, 1.7 ms per candidate on one torch
CPU thread). Differences are in training only (`configs/docverify-v5.yaml`, `train.docverify2`): a step draws whole pictures and takes every candidate
the runtime scores (Hough top 4 and the model outline), per-candidate cross entropy plus a listwise term over each picture's candidates, sources
balanced inside a set, dropout 0.2 before the classifier (training only, not exported), blur/occlusion/gamma/noise augmentation, candidate sets
added to the v1 mix (SmartDoc frames, generated no-document pictures, four more synthetic sets). All crops are regenerated with the current
rectifier (warp capped at 192 x 192 area). Operating points `fp1`/`fp2` are picked on rf4 dev_neg as before (`config.postprocess.thresholds`).

Result on rf4 dev (819 document pictures, Hough top 4 plus the model outline; false = share of 426 document-free pictures answered):

| model | operating point | s1 | s2 | s5 | false |
|---|---|---|---|---|---|
| 0.1.0 | fp1 | 29.9 | 40.7 | 49.2 | 0.9% |
| 0.1.0 | fp2 | 31.0 | 42.1 | 51.9 | 1.9% |
| 0.2.0 | fp1 | 30.3 | 41.0 | 49.9 | 0.9% |
| 0.2.0 | fp2 | 31.3 | 43.3 | 53.0 | 1.9% |

The difference is within run-to-run spread (the same recipe under other seeds, with and without weight averaging, lands between 41 and 43.5 at
fp2). Dev quads of the Roboflow and Kaggle projects are polygon fits (IoU >= 0.93 with the masks), so 2% of the diagonal is near their own noise:
compare s5 for choice quality (perfect chooser over the same candidates: 75.2 at 5%, 56.4 at 2%).
