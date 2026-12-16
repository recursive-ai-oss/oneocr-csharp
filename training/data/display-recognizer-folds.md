# Fold display recognizers (seg7-v3): data and models

Display-only line recognizers (crnn-v0 layer types, 48 px input, charset-seg7-v1, script `Qseg`, 2,302,024 parameters, 4.6 MB fp16) trained in the four folds
of `display_pool_folds.json`, plus one trained on all folds. A fold's model never saw that fold's photographs or any near-duplicate of them
(dhash distance <= 10), and starts from random weights: the earlier display recognizer (seg7-v2 0.1.0) trained on 4,896 of the 11,516 real crop rows
and 844 of 2,800 point rows whose photograph is a near-duplicate of a pool photograph, so it is not a clean starting point.

Provenance of every training line: the datasets' own digit and point boxes (real display sets, as in `display-real-lines`), the readout of an
AI-generated device photograph (the prompt's text; kept or dropped by the keep chain, never relabelled), Zenodo meter digit crops (CC BY),
exact-truth procedural renderings, and the pool's own truth lines (text shipped with the evaluation photographs of the real display set and Commons
photographs, eye-marked) cut as truth boxes and as the fold refiner's found lines with random margins and end shifts. Pool lines enter a model only
from the other folds.

| fold | real rows dropped as near-duplicates (train / point pack) | pool text crops | pool dev-set crop rows | run seconds (4070) |
|---|---|---|---|---|
| 0 | 772 / 120 | 1,632 | 217 | 2,348 |
| 1 | 2,676 / 104 | 1,640 | 201 | 2,376 |
| 2 | 684 / 136 | 1,752 | 222 | resumed once (about 2,350) |
| 3 | 764 / 484 | 1,744 | 227 | 2,254 |
| all | 0 / 0 | 2,256 | 289 | 2,192 |

384 rows of SSDI (one scene, not in the pool) are kept in every fold. 40,000 steps, batch 124, AdamW 1.5e-3 with warm-up and decay, bf16 CTC;
the last checkpoint is the model (nothing is selected on pool photographs).

Exports (fp16, `export.family`, calibration curve of each fold fitted on the other folds' out-of-fold readings, parity fixtures from real validation crops):

| model | SHA-256 |
|---|---|
| fold 0 | `0b89624e5724897044593e7429109b11428e5d8cffba457634866f792e4108fb` |
| fold 1 | `7c10c78898ee502d95c5a9ba05613cc0a6ac54cbe373deba05cf143738a8ee0b` |
| fold 2 | `468c7faf518db82b3828b72133fe2e5aaf0ef772d7c66e480d018c603f2fa4d4` |
| fold 3 | `18af8a6331dee29ca3536a2ce5c76ff53f4407dfe6d8721d38812d54d6e066f1` |
| all folds (candidate; has seen every pool photograph, never score it on the pool) | `d89f50c78849831e3a283667f6256c8b5f9ba94e79111b80c10f7b79f225414a` |

Reproduce: `gen.display_fold_lines` (per-fold data), `train/display_folds.sh`, `eval.display_pool_read_folds` (out-of-fold table and calibration check),
`export.display_fold_curves`, `export/display_fold_export.sh`.
