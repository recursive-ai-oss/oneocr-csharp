# Display window finder 0.2.0 and its folds: data manifest

Same architecture and container as the window finder 0.1.0 (dbnet-lite-v1, 9 layout classes, 677,526 parameters, 1.37 MB fp16; whole
photograph at a 512 px long side, layout class `display`). What changes is how the real display photographs are used: every real photograph
we hold (the development slices and the real evaluation set, 1,019 photographs) is one pool, and a model may train on a pool photograph only
through folds (`gen/display_pool_folds.py`, `configs/dbnet-poolfold.yaml`).

- **Folds:** 4, balanced per source; near-duplicates (64-bit difference hash within 10 bits: burst frames, crops and rescales of one file)
  are grouped first and each group lands in one fold. The assignment is `display_pool_folds.json` (id, source, hash, fold).
- **Per fold:** one model trained without that fold's photographs and without every base training picture that is a near-duplicate of one of
  them (107-236 real and 22-73 generated base photographs per fold), starting from our own 0.3.0 detector weights, which have never seen a
  display photograph. The model of fold F is the only one that scores fold F. `winfind-0.2.0-f0..f3.onm`.
- **Candidate:** the same recipe on all four folds, `winfind-0.2.0.onm`, with parity fixtures.
- **Recipe:** 16,000 steps, batch 16, lr 1e-4 (warm-up 300), 512 canvas, batch norm frozen, loss as the earlier finder (layout BCE + dice on
  the display channel, text head as an auxiliary). Tried on fold 0 and not kept (no change beyond noise, Commons-style photographs stay at
  58-61% window coverage): a larger pool share (0.40 instead of 0.22), a 640 px canvas, and a separate share for the in-scene photographs.

| source (config name) | share | pictures (fold 0 / all folds) | label provenance |
|---|---|---|---|
| scan_real | 0.15 | 4,541 / 4,771 | real display photographs with the box labels their datasets ship (training side of each source) |
| scan_real_far | 0.12 | 4,055 / 4,281 | zoomed-out copies of the above; truth moved with the paste |
| scan_pool | 0.12 | 888 / 1,213 | pool photographs of the other folds with their pool truth (dataset boxes; boxes marked by eye on the evaluation slices) |
| scan_pool_far | 0.10 | 730 / 1,016 | zoomed-out copies of the above |
| scan_ai | 0.10 | 11,058 / 11,149 | generated device photographs checked against the readout they were asked to show; the prompt is the truth |
| scan_ai_far | 0.06 | | zoomed-out copies |
| scan_scene | 0.05 | 3,364 | exact-truth synthetic device scenes |
| scan_docs | 0.30 | 4,236 | exact-truth synthetic pages and CORD v2 receipts (CC BY 4.0); no display window |

Pool photographs and their sources: YUVA EB (CC0, dataset digit boxes), Yandex water meters (dataset counter boxes; display data under the
display-data licence ruling), Roboflow and Kaggle seven-segment sets (dataset boxes; licences in the display-data verdicts), Wikimedia Commons
and DataCluster photographs of the evaluation slices (per-file licences; boxes marked by eye). A photograph without a window gets the padded union
of its readout boxes. Truth corrections: `display_label_fixes.md`. Reporter photographs and the outline sets are never part of the pool.

Result (out-of-fold, 4 fold models, pooled; window coverage / refiner line recall; winfind-0.1.0 is a reference that saw near-duplicates of
part of the pool): 94.0 / 77.4 against 94.8 / 77.7; real evaluation slice 78.3 / 59.6 against 82.5 / 56.6; Commons photographs 68.1 / 41.5
against 73.3 / 38.5. No window on 330 document pages.
