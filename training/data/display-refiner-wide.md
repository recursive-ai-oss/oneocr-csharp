# Display refiner with wide windows and panels: data manifest

Same folds, start weights and evaluation as the fold refiners in `display-refiner-folds.md`; the differences are the windows and two added sources.
The finder proposes whole-device windows on in-scene photographs (median window 35 times the area of a readout the refiner then misses), so these
runs see much wider windows and many panels with several readouts of different sizes.

Builder: `gen/display_refiner_folds.py fold --wide-p 0.5 --wide-max 3.0 --scene-copies 12 --scene-cap 3000 --panels 3000`; config
`configs/dbnet-refinew2.yaml` (16,000 steps, batch 14, seed 2111, batch norm frozen); driver `train/refinew_fold.sh` with `VARIANT=w2`;
export `export/refiner_wide_export.sh`. Pictures are deleted after each run.

| source | what it is | label provenance |
|---|---|---|
| pool | window crops (5 per photograph; 50 % of the extra copies cut wide: margin 30-300 % of the window) of the pool photographs of the other folds, in-scene photographs excluded | the datasets' own readout boxes, or the boxes marked by eye on the evaluation slices (training use of eye-marked pool truth, k-fold only, is permitted for display data) |
| pool-scene | the in-scene pool photographs (Wikimedia Commons, thermometer photographs) of the other folds, 12 copies each, 70 % cut wide | boxes marked by eye on the evaluation slices |
| panel | 3,000 compositions of 2-6 readout crops pasted at different scales on a flat canvas (gen/display_panels.py), 3 window crops each, 50 % wide | the dataset boxes / pool boxes of the crops; each truth box is where its crop was pasted |
| pool-scan, real, real-neg, ai, scene, docs | as in `display-refiner-folds.md` (scene: 3,000 pictures) | as there |

Sample shares: pool-scene 0.14, pool 0.15, pool-scan 0.06, panel 0.14, real 0.13, real-neg 0.02, ai 0.06, scene 0.08, docs 0.20.
Readout crops for panels come only from the other folds' pool photographs and the base real pictures that are not near-duplicates of the held-out
fold (64-bit difference hash, distance <= 10, as for the other builders).

## Exports (fp16 containers; post-processing text threshold 0.3, text expand 0.6, layout 0.6 / 0.85)

| file | SHA-256 |
|---|---|
| refiner-0.5.0-f0.onm | a8b065aecd5a16e8785c6db2001e08c211b8cb2eae05e005017b1a235acdeb62 |
| refiner-0.5.0-f1.onm | fcbcee4625639aaa71fdd5ca287b53fd065a6d42ae2d0cef02ff167507bceef1 |
| refiner-0.5.0-f2.onm | f98ce7b53d50f60a267e5140bb227b46fa977000bf56d382665f3bc14ee934a8 |
| refiner-0.5.0-f3.onm | 66bff95f6197210ce4b3139ed981711557445fac6e72437719668f30b05ea20b |
| refiner-0.5.0.onm (every fold) | 6b90239abe615ba19ea45b5961502abcdaa7f4f0ad2bd5ae45a846fb2c4484e3 |

The every-fold model has trained on the evaluation photographs of the pool: it is never scored on the pool.
