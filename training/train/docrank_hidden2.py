"""Best candidate distance on documents whose truth leaves the frame (cropped by the picture edge), by how many corners are outside."""
import os
from pathlib import Path

import numpy as np

from train.docrank_data import RankSet

root = Path(os.path.expandvars("${ONEOCR_HOME}/u197/pool"))
cs = RankSet(root / "synth-val-hard")
best = {}
for i in range(len(cs)):
    best[int(cs.pic[i])] = min(best.get(int(cs.pic[i]), 9.0), cs.worst[i])
rows = {}
for p in cs.doc_pics:
    info = cs.pics[p]
    t = np.array(info["truth"]).reshape(4, 2)
    k = int(((t[:, 0] < -1) | (t[:, 0] > info["width"] + 1) | (t[:, 1] < -1) | (t[:, 1] > info["height"] + 1)).sum())
    rows.setdefault(k, []).append(best.get(p, 9.0))
for k in sorted(rows):
    b = np.array(rows[k])
    print(f"corners outside {k}: n={len(b)} best<=2% {np.mean(b <= .02):.2f} <=5% {np.mean(b <= .05):.2f} median {np.median(b):.3f}")
