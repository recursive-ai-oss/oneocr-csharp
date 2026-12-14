# ruff: noqa: E501
"""Where a ranker loses against the perfect chooser on dev: choice (argmax) vs rejection (threshold), per source, plus the same on a training set.

Usage: uv run python -m train.docrank_diag CONFIG.yaml CHECKPOINT [--train SET]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from models.docrank import DocRank
from train.docrank import predict, pth
from train.docrank_data import RankSet, best_per_pic, ceiling, evaluate


def choice_table(cs: RankSet, p: np.ndarray, tol: float = 0.02) -> dict:
    bd = best_per_pic(cs, p)
    best = {}
    for i in range(len(cs)):
        best[int(cs.pic[i])] = min(best.get(int(cs.pic[i]), 9.0), cs.worst[i])
    out: dict = {}
    for pi in cs.doc_pics:
        s = out.setdefault(cs.pics[pi]["source"], {"n": 0, "ceil": 0, "argmax": 0})
        s["n"] += 1
        s["ceil"] += best.get(pi, 9.0) <= tol
        s["argmax"] += pi in bd and bd[pi][1] <= tol
    return {
        k: {"n": v["n"], "ceil": round(100 * v["ceil"] / v["n"], 1), "argmax": round(100 * v["argmax"] / v["n"], 1)} for k, v in out.items()
    }


def main() -> None:
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(sys.argv[1]).read_text()))))
    ck = torch.load(sys.argv[2], map_location="cuda", weights_only=False)
    model = DocRank(ck["config"]).cuda()
    model.load_state_dict(ck["model"])
    root = pth(cfg["data"]["root"])
    dev, neg = RankSet(root / cfg["data"]["dev"]), RankSet(root / cfg["data"]["dev_neg"])
    pd, pn = predict(model, dev), predict(model, neg)
    print("ceiling", ceiling(dev))
    print(json.dumps(choice_table(dev, pd), indent=0))
    r = evaluate(dev, neg, pd, pn)
    for k in r:
        print(k, {a: b for a, b in r[k].items() if a != "per_source"})
        print(json.dumps(r[k]["per_source"]))
    if "--train" in sys.argv:
        tr = RankSet(root / sys.argv[sys.argv.index("--train") + 1])
        print("train set", tr.name, ceiling(tr), json.dumps(choice_table(tr, predict(model, tr))))


if __name__ == "__main__":
    main()
