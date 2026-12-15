# ruff: noqa: E501
"""Candidate recall by source on a slice: which source holds a correct candidate, and how far the best one is when none is within 2%."""
import json
import os
import sys
from pathlib import Path

import numpy as np

from models.docrank import SOURCES
from train.docrank_data import RankSet
from train.docrank_slices import META, groups_for

root = Path(os.path.expandvars("${ONEOCR_HOME}/u197/pool"))
home = Path(os.path.expandvars("${ONEOCR_HOME}/data/outline"))
tag = sys.argv[1]
for name in sys.argv[2:]:
    cs = RankSet(root / name)
    mp = home / META[name] / "meta.jsonl"
    meta = [json.loads(line) for line in mp.read_text().splitlines()]
    g = groups_for(name, cs, meta)
    pics = [p for p, t in g.items() if tag in t]
    src_ok = {s: 0 for s in SOURCES}
    best = {}
    best_src = {}
    for i in range(len(cs)):
        p = int(cs.pic[i])
        if p not in g or tag not in g[p]:
            continue
        s = SOURCES[int(cs.src[i])]
        if cs.worst[i] <= 0.02 and (p, s) not in best_src:
            best_src[(p, s)] = 1
            src_ok[s] += 1
        best[p] = min(best.get(p, 9.0), cs.worst[i])
    b = np.array([best.get(p, 9.0) for p in pics])
    n = len(pics)
    print(f"{name}|{tag}: n={n} none-at-all {(b > 8).mean():.3f}")
    print("  per-source correct:", {k: round(v / n, 3) for k, v in src_ok.items()})
    print("  best<=2%", round((b <= .02).mean(), 3), "2-3%", round(((b > .02) & (b <= .03)).mean(), 3), "3-5%", round(((b > .03) & (b <= .05)).mean(), 3),
          "5-10%", round(((b > .05) & (b <= .10)).mean(), 3), ">10%", round(((b > .10) & (b <= 8)).mean(), 3))
