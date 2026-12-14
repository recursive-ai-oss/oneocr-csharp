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
