# Draft: `script-id-v0` container architecture

A proposed `architecture` section for the model container, for a runtime that reads the line script identifier. The identifier decides which
script-family recognizer reads a line crop. The trainer (`train.script_id`), the exporter (`export.script_id`) and the parity fixtures
(`export.script_id fixtures`) already produce files in this shape, using the container's existing envelope (magic, manifest, 64-byte-aligned fp16
tensors). Only the architecture id and the layer graph below are new; the one new operation is the mean over columns.

Model: `models/script_id.py`. A small convolutional classifier in the style of the CRNN recognizer's conv stack, with the sequence model replaced
by an average over the line's columns (global average pooling along the reading axis) and a linear layer.

## Input

Same envelope as the recognizers: grayscale crop scaled to height 32 (width scaled in proportion), `(p / 255 - 0.5) / 0.5`, one channel.
A vertical line is turned a quarter turn counter-clockwise first, as for the recognizers. A line with width < the column stride reads as one column.

## Manifest

- `architecture`: `"script-id-v0"`, `input`: `{"height": 32, "channels": 1, "mean": 0.5, "std": 0.5, "invert": false}`.
- `charset`: `["<blank>", <class names...>]`. It is the class list, not an output alphabet; class `i` is `charset[i + 1]`.
- `config`:
  ```json
  {"conv": [{"out": 16, "kernel": [3,3], "padding": [1,1], "pool": [2,2]},
            {"out": 32, "kernel": [3,3], "padding": [1,1], "pool": [2,2]},
            {"out": 64, "kernel": [3,3], "padding": [1,1], "pool": [2,1]},
            {"out": 96, "kernel": [3,3], "padding": [1,1], "pool": [2,1]},
            {"out": 128, "kernel": [2,3], "padding": [0,1], "pool": null}],
   "classes": 16,
   "labels": [{"name": "latn", "script": "Latn"}, {"name": "zh-Hans", "script": "Hani"}, "..."],
   "temperature": 1.0}
  ```
  `labels[i].script` is the ISO 15924 code of the family recognizer the class routes to (several classes may share a script, for example
  zh-Hans and zh-Hant both route to `Hani`; ar, fa and ur are one class `arab`). `temperature` is a scalar fitted on a calibration split.
- No `calibration` per-script curves (they belong to the recognizers).

## Layer graph (tensors fp16 in the file, fp32 compute, batch norm folded)

| step | op | tensors |
|---|---|---|
| `conv.i` (i = 0..4) | conv with the block's kernel, stride 1, zero padding (`padding` is [rows, cols]), + bias, ReLU, then max-pool `pool` (kernel = stride; none when `null`) | `conv.i.weight` [out, cin, kh, kw], `conv.i.bias` [out] |
| `mean` | the height is 1 after `conv.4`; average over the T columns: sum in float32 left to right, divided by T | none |
| `fc` | linear 128 -> classes | `fc.weight` [classes, 128], `fc.bias` |
| output | `softmax(fc / temperature)`; the answer is the arg-max; the confidence is its probability | none |

Heights: 32 -> 16 -> 8 -> 4 -> 2 -> 1 (the last conv has kernel height 2, no padding). The column stride is 2 x 2 x 1 x 1 = 4: T = floor(W / 4), at
least 1. Padded columns are not part of a line: batching pads with columns that must not enter the mean (the PyTorch trainer masks them).

These are the same conv, ReLU and max-pool kernels as `crnn-v0` (same tap order and 16-lane accumulation rule); only `mean` and the softmax
over a short vector are new.

## Parity fixtures

`export.script_id fixtures` writes `fixtures.json` plus raw little-endian float32 files (each < 1 MB): per line the `input`, `conv.0` ..
`conv.4` (after ReLU and pool, [C, H, W]), `mean` [128], `fc` [classes] (logits), the expected probabilities and answer, and the fp32-vs-fp64
floor per layer. They are computed in fp32 from the exported (fp16-rounded) tensors.

## Routing use

Page-level use is a vote over the lines (the C# side decides the rule); the per-line probability is calibrated only by `temperature`.
`OcrOptions.Languages`, when set, restricts or replaces the identifier's decision.
