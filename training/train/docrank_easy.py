"""Lists the easy pictures a ranker does not keep at the thresholds of the document-free dev pictures (what failed and why).

Usage: uv run python -m train.docrank_easy CONFIG CHECKPOINT [--rank MAX,PALE_KEEP,PALE_LAST]

For each missed picture: the picture's share of the frame, tilt, the best candidate's source, probability and error, and the best
available candidate's error (so "no candidate" and "wrong choice" and "rejected" are separate).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import yaml

from models.docrank import SOURCES, DocRank
from train.docrank import predict, pth, rank_spec
from train.docrank_data import RankSet, best_per_pic, threshold_for, tilt_deg

if __name__ == "__main__":
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(sys.argv[1]).read_text()))))
    ck = torch.load(sys.argv[2], map_location="cuda", weights_only=False)
    model = DocRank(ck["config"]).cuda()
    model.load_state_dict(ck["model"])
    root, spec = pth(cfg["data"]["root"]), rank_spec(cfg)
    neg = RankSet(root / cfg["data"]["dev_neg"], **spec)
    easy = RankSet(root / "easy-val", **spec)
    bn = best_per_pic(neg, predict(model, neg))
    be = best_per_pic(easy, predict(model, easy))
    meta = [json.loads(line) for line in (pth("${ONEOCR_HOME}/data/outline/easy-val") / "meta.jsonl").read_text().splitlines()]
    for rate in (0.01, 0.02):
        thr = threshold_for([v[0] for v in bn.values()], len(neg.neg_pics), rate)
        bad = [p for p in easy.doc_pics if not (p in be and be[p][0] >= thr and be[p][1] <= 0.02)]
        print(f"== rate {rate} thr {thr:.4f}: {len(bad)} of {len(easy.doc_pics)} missed")
        for p in bad:
            m = meta[int(easy.pics[p]["id"])]
            lo = min((easy.worst[i] for i in range(len(easy)) if easy.pic[i] == p), default=9.0)
            p_, w_, s_ = be.get(p, (0, 9, 0))
            print(f"  pic {p} kind {m['kind']} share {m['share']} tilt {m['tilt']} area {m['area']} bg {m['bg_lum']} | best p {p_:.3f} err {w_:.3f}"
                  f" src {SOURCES[s_]} | best available {lo:.3f}")
