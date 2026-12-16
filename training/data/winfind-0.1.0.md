# Display window finder 0.1.0: data manifest

The finder reads a whole photograph once on a 512 px canvas and marks display windows (layout class `display`, stride 8); the display
refiner and the display recognizer then run only inside those windows. Architecture and container are those of the display refiner
(dbnet-lite-v1, 9 layout classes, 677k parameters, 1.37 MB fp16), so the C# detector kernels run it unchanged.

Lineage (our own weights only, no third-party weights): display refiner 0.2.0 final checkpoint -> `configs/dbnet-winfind-512.yaml`
(8,000 steps, whole pictures) -> `configs/dbnet-winfind-512f.yaml` (8,000 steps, adds zoomed-out copies). The exported file is the second
round's final checkpoint. Trial that was not exported: `dbnet-winfind-384.yaml` (384 px canvas; lower recall on the dev slices).

Data is built by `gen/make_display_windows.sh` (whole pictures only; tiles only as pictures with no window) and
`gen/display_far_scenes.py` (zoomed-out copies).

| source (config name) | share (round 2) | pictures (train) | label provenance |
|---|---|---|---|
| scan_real | 0.22 | 4,346 whole + 425 window-free tiles | real display photos with the box labels their datasets ship (Roboflow and Kaggle sets with their own digit boxes, SSDI, the Yandex water meters with the EXIF turn applied, YUVA training-side photos), held-out photos excluded; licences in the display-data verdicts |
| scan_real_far | 0.20 | 4,281 | the pictures above shrunk to 0.3-0.65 of their size into a larger scene made of their own blurred colours; truth moved with the paste |
| scan_ai | 0.12 | 10,240 whole + window-free tiles | generated device photographs checked against the readout they were asked to show (keep or drop only); the prompt is the truth; the few real photos in that pool are left out |
| scan_ai_far | 0.08 | 5,521 | the same, zoomed out |
| scan_scene | 0.06 | 3,364 | exact-truth synthetic device scenes |
| scan_docs | 0.32 | 4,236 | exact-truth synthetic pages (light and dark) and CORD v2 receipts (CC BY 4.0): no display window, the pictures the finder must stay quiet on |

Round 1 used the same sources without the two zoomed-out ones (shares 0.38 / 0.20 / 0.10 / 0.32).

Loss: layout BCE + dice on the `display` channel (weight 1 each) with the text head kept as an auxiliary (0.5). Augmentation: image scale
0.55-1.0 of the canvas, quarter turns, tilt up to 15 degrees, faint text, marks, photometric jitter, as the refiner run uses.

Held out, never trained on and never selected on beyond the stated dev slices (`seg7-real-dev` `realdev1`, the Yandex water-meter
held-out slice `yandex-held2`, and zoomed-out copies of both): the real eval set, the issue reporter's photos, every outline eval set.
A difference-hash check (`eval/overlap_dhash.py`, 6 bits) of the dev slices against the training pictures found 3 near-duplicates in
those two slices (left out of every table) and many in the per-source `rd2-*` dev sets (their sources hold near-identical frames across
groups), which are therefore not used for any claim. No label was written or edited by hand: boxes are each dataset's own or exact
synthetic truth.
