"""Diagnosis of a verifier checkpoint on the dev candidates: why a document picture with a correct candidate is not answered correctly.

Usage: uv run python -m train.docverify_diag CONFIG.yaml CHECKPOINT OUTDIR [--rate 0.02]
Writes diag.json (counts per source) and PNG strips of crops (the chosen candidate and the best correct one) for a sample of misses.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from models.docverify import DocVerify
from train.docverify import CandSet, best_per_pic, predict, pth, score


def main() -> None:
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(sys.argv[1]).read_text()))))
    ck = torch.load(sys.argv[2], map_location="cuda", weights_only=False)
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rate = float(sys.argv[sys.argv.index("--rate") + 1]) if "--rate" in sys.argv else 0.02
    d = cfg["data"]
    root = pth(d["root"])
    model = DocVerify(ck["config"]).to("cuda")
    model.load_state_dict(ck["model"])
    dev, neg = CandSet(root / d["dev"]), CandSet(root / d["dev_neg"])
    pd, pn = predict(model, dev), predict(model, neg)
    r = score(dev, neg, pd, pn, 4, rate)
    thr = r["threshold"]
    ok4 = dev.is_model | (dev.rank < 4)
    res: dict[str, dict] = {}
    samples = []
    for p in dev.doc_pics:
        m = np.nonzero((dev.pic == p) & ok4)[0]
        src = dev.pics[p]["source"].split("/")[-1]
        s = res.setdefault(src, {"n": 0, "no_correct_candidate": 0, "correct_chosen": 0, "wrong_chosen": 0, "below_thr_correct_best": 0,
                                 "below_thr_wrong_best": 0, "chosen_worst_2_5": 0, "chosen_worst_gt5": 0})
        s["n"] += 1
        has_correct = len(m) and (dev.worst[m] <= 0.02).any()
        if not len(m) or not has_correct:
            s["no_correct_candidate"] += 1
            continue
        b = m[np.argmax(pd[m])]
        good = m[dev.worst[m] <= 0.02]
        g = good[np.argmax(pd[good])]
        if pd[b] < thr:
            s["below_thr_correct_best" if dev.worst[b] <= 0.02 else "below_thr_wrong_best"] += 1
            samples.append(("belowthr", b, g))
        elif dev.worst[b] <= 0.02:
            s["correct_chosen"] += 1
        else:
            s["wrong_chosen"] += 1
            s["chosen_worst_2_5"] += 0.02 < dev.worst[b] <= 0.05
            s["chosen_worst_gt5"] += dev.worst[b] > 0.05
            samples.append(("wrong", b, g))
    bn = best_per_pic(neg, pn, 4)
    fals = sorted(((v[0], p) for p, v in bn.items() if v[0] >= thr), reverse=True)
    res["_neg"] = {"threshold": thr, "false": len(fals), "n_neg": len(neg.neg_pics),
                   "neg_best_score_quantiles": [float(np.quantile([v[0] for v in bn.values()], q)) for q in (0.5, 0.9, 0.95, 0.98, 0.99)]}
    (out / "diag.json").write_text(json.dumps(res, indent=1, default=int))
    print(json.dumps(res, indent=1, default=int))
    rng = np.random.default_rng(0)
    for kind in ("wrong", "belowthr"):
        pick = [s for s in samples if s[0] == kind]
        pick = [pick[i] for i in rng.permutation(len(pick))[:16]]
        if pick:
            rows = [np.concatenate([dev.crops[dev.crop[b]], dev.crops[dev.crop[g]]], 1) for _, b, g in pick]
            while len(rows) % 4:
                rows.append(np.zeros_like(rows[0]))
            grid = np.concatenate([np.concatenate(rows[i : i + 4], 1) for i in range(0, len(rows), 4)], 0)
            Image.fromarray(grid).save(out / f"{kind}.png")
    # the document-free pictures answered at the threshold
    crops = []
    for _, p in fals[:20]:
        m = np.nonzero((neg.pic == p) & (neg.is_model | (neg.rank < 4)))[0]
        crops.append(neg.crops[neg.crop[m[np.argmax(pn[m])]]])
    if crops:
        while len(crops) % 5:
            crops.append(np.zeros_like(crops[0]))
        Image.fromarray(np.concatenate([np.concatenate(crops[i : i + 5], 1) for i in range(0, len(crops), 5)], 0)).save(out / "false.png")


if __name__ == "__main__":
    main()
