# Display refiner 0.3.0 (candidate, not pinned): data manifest

Architecture and container are those of refiner 0.2.0 (dbnet-lite-v1, 9 layout classes, 1.37 MB fp16). Run: `configs/dbnet-refine3.yaml`, 10,000 steps from the first
refiner's final checkpoint (as the 0.2.0 run began), snapshot 8,000 exported. Control without the extra shares: `configs/dbnet-refine3fix.yaml`.
Random initialisation lineage only; no third-party weights.

| source (config name) | share | crops (train) | label provenance |
|---|---|---|---|
| scan_real | 0.20 | 9,871 (+468 val) | real display photos with the box labels their datasets ship (digit-row unions of the dataset's own digit boxes; counter polygons for the water meters), held-out photos excluded; whole picture and half-size tiles at 512 px |
| scan_hard_real | 0.16 | 6,318 (1,155 photos) | the same photos the 0.2.0 refiner missed a readout on, every scan tile that touches the display |
| scan_ai, scan_hard_ai | 0.08, 0.05 | 8,277; 822 (240 photos) | generated device photographs checked against the readout they were asked to show (keep or drop only); the prompt is the truth |
| scan_scene | 0.09 | 8,393 | exact-truth synthetic device scenes |
| scan_docs | 0.26 | see `training/configs` | exact-truth synthetic pages and CORD v2 receipts (CC BY 4.0), no display window: the pictures the scan must stay quiet on |
| display_scene, display_pool, display_real | 0.04, 0.04, 0.08 | window crops of the same pools | as above, cropped to the display window |

Mining (gen/display_hard_mine.py, refiner 0.2.0 on the scan crops, readout-sized lines only): real 6,464 counted crops, 1,491 hard (missed readout types: small 436, with printed labels
beside 478, turned 261, faint 81, wide drum strips 96); ai first 3,500 crops, 275 hard of 2,817. Scenes are not mined: their truth lists every legend, so nearly every crop looks hard.

Water-meter correction: the Yandex water-meter photos (CC BY-NC-ND 4.0, used for display data only) were converted without applying the EXIF turn that a quarter of the files carry; the
dataset's polygons are in the turned picture, so those boxes sat beside the counter (training labels and the held-out slice alike). `gen/display_real.py` now applies the turn; the
pool is rebuilt with `gen/display_pool_swap.py` (same split, same repeat of 2). Strip-type misses of the 0.2.0 refiner on the training crops fell from 720 to 96 with the corrected boxes.

Held out, never trained on or selected on beyond the stated dev slices: the real eval set, the issue reporter's photos, the Yandex held-out slice (selection only), `seg7-real-dev-v1` (selection only).
No label was written or edited by hand: boxes are each dataset's own or exact synthetic truth.
