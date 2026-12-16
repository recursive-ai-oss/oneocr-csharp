# Display refiner in folds: data manifest

The refiner reads one window of a photograph (the window grown by a margin, scaled to 512 pixels on its long side) and returns the readout lines
inside it. These models are trained over the same four folds as the window finder (`display_pool_folds.json`): the model of fold F never saw the
photographs of fold F, nor any base picture that is a near-duplicate of one of them (64-bit difference hash, Hamming distance <= 10), and every
run starts from our own 0.3.0 detector weights, which have never seen a display photograph. The candidate (`refiner-0.4.0`) is trained on every fold.

Builder: `gen/display_refiner_folds.py`; config: `configs/dbnet-refinefold.yaml` (14,000 steps, batch 14, seed 2111, batch norm frozen);
driver: `train/refine_fold.sh`. Pictures are deleted after each run; the builder regenerates them from the pool and the finder's base pictures.

| source | what it is | label provenance |
|---|---|---|
| pool | window crops (5 per photograph, margin 8-28 %, edges moved up to 10 %, 30 % of the extra copies cut wide: margin 30-120 %) of the pool photographs of the other folds | the datasets' own readout boxes where a dataset shipped them; boxes marked by eye on the evaluation slices otherwise (training use of eye-marked pool truth, k-fold only, is permitted for display data) |
| pool-scan | whole picture and two window-free tiles of those photographs | same |
| real | window crops (2 per photograph, same jitter, 20 % wide) of the other real display photographs | box labels shipped with the datasets (licences: see `display_sources.yaml`) |
| real-neg | window-free tiles of those photographs | same |
| ai | 4,000 generated device photographs | the prompt is the truth; each was checked against its intended readout before use |
| scene | 2,000 synthetic device scenes | exact-truth generator output |
| docs | 4,236 document pages and receipts, no display window | exact-truth synthetic pages; CORD v2 (CC BY 4.0) |

Sample shares in training: pool 0.26, pool-scan 0.06, real 0.20, real-neg 0.03, ai 0.10, scene 0.06, docs 0.22.

## Per fold

| run | held-out photographs | pool photographs trained on | base photographs removed as near-duplicates (real / ai / scene) | window crops (pool / real / ai / scene) |
|---|---|---|---|---|
| f0 | 288 | 731 | 241 / 73 / 19 | 3,655 / 8,240 / 4,000 / 2,000 |
| f1 | 258 | 761 | 138 / 22 / 40 | 3,805 / 8,464 / 4,000 / 2,000 |
| f2 | 245 | 774 | 114 / 57 / 16 | 3,870 / 8,480 / 4,000 / 2,000 |
| f3 | 228 | 791 | 215 / 62 / 32 | 3,955 / 8,304 / 4,000 / 2,000 |
| all | 0 | 1,019 | 0 / 0 / 0 | 5,095 / 8,692 / 4,000 / 2,000 |

The all-folds candidate has trained on the evaluation photographs of the pool: it is never scored on the pool.

## Exports (fp16 containers, 1,372,872 bytes each; candidate 1,372,936)

Post-processing in the manifest: text threshold 0.3, text expand 0.6, layout threshold 0.6, layout expand 0.85 (the shipped refiner uses expand 0.4).

| file | SHA-256 |
|---|---|
| refiner-0.4.0-f0.onm | ea33c58409e8c870b654378b383227c32fa70bfa758513fbb2c9743b8346c65a |
| refiner-0.4.0-f1.onm | 5a8dc08395bf960b8572df9d0cdd5f13a6f8ade0bcfea09b0fc44745758b2c36 |
| refiner-0.4.0-f2.onm | bba1c67a731a2f3a6bf5b7a3f1ad2e6abbbaebc8be6f55539226a116e1bfd9df |
| refiner-0.4.0-f3.onm | d2ba4017d0d4400d1b9b80863a1dbdd987db650f88321f22a3c6e44308847559 |
| refiner-0.4.0.onm (every fold) | 2033d91bece88384edd4734a5475f674c278bb73be53c95efd57ed407c9ef4f5 |
