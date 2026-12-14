# ruff: noqa: E501
"""Are the 'partly hidden' pictures ones whose truth quad leaves the frame? Prints how often, and the best candidate's distance to the truth clipped to the frame."""
import json
import os
from pathlib import Path

import numpy as np

from train.docrank_data import RankSet, pair_dist

root = Path(os.path.expandvars("${ONEOCR_HOME}/u197/pool"))
home = Path(os.path.expandvars("${ONEOCR_HOME}/data/outline"))
for name, d in (("synth-val-hard", "val-hard"), ("synth-val", "val"), ("rf4-dev", "rf4/dev")):
    cs = RankSet(root / name)
    meta = [json.loads(line) for line in (home / d / "meta.jsonl").read_text().splitlines()]
    out, n_hid, close = 0, 0, 0
    for p in cs.doc_pics:
        info = cs.pics[p]
        m = meta[int(info["id"])]
        w, h = info["width"], info["height"]
        t = np.array(info["truth"]).reshape(4, 2)
        outside = bool((t[:, 0] < -1).any() or (t[:, 0] > w + 1).any() or (t[:, 1] < -1).any() or (t[:, 1] > h + 1).any())
        hid = float(m.get("visible", 1) or 1) < 0.8 * float(m.get("area", 1) or 1)
        out += outside
        n_hid += hid
        if outside:
            tc = np.clip(t, [0, 0], [w, h])
            diag = (w * w + h * h) ** 0.5
            idx = np.nonzero(cs.pic == p)[0]
            best = min((pair_dist(cs.corners[i], tc.reshape(-1), diag) for i in idx), default=9)
            close += best <= 0.02
    print(f"{name}: docs {len(cs.doc_pics)}, truth outside frame {out}, visible<0.8 area {n_hid}, outside with candidate within 2% of the clipped truth {close}")

    # candidates themselves: do any leave the frame, and how far is the best from the (unclipped) truth on cropped documents
    cs = RankSet(root / "synth-val-hard")
    ob = 0
    for i in range(len(cs)):
        info = cs.pics[int(cs.pic[i])]
        c = cs.corners[i].reshape(4, 2)
        ob += bool((c[:, 0] < -1).any() or (c[:, 0] > info["width"] + 1).any() or (c[:, 1] < -1).any() or (c[:, 1] > info["height"] + 1).any())
    print(f"synth-val-hard candidates with a corner outside the frame: {ob} of {len(cs)}")
