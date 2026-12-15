# ruff: noqa: E501
"""Montage of dev pictures where the ranker's choice misses a correct candidate: chosen quad red, dataset quad green, best candidate blue.

Usage: uv run python -m train.docrank_montage CONFIG.yaml CHECKPOINT OUT.png [--n 24] [--source SUBSTR]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from models.docrank import DocRank
from train.docrank import predict, pth
from train.docrank_data import RankSet, best_per_pic


def main() -> None:
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(sys.argv[1]).read_text()))))
    ck = torch.load(sys.argv[2], map_location="cuda", weights_only=False)
    model = DocRank(ck["config"]).cuda()
    model.load_state_dict(ck["model"])
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 24
    sub = sys.argv[sys.argv.index("--source") + 1] if "--source" in sys.argv else ""
    root = pth(cfg["data"]["root"])
    dev = RankSet(root / cfg["data"]["dev"])
    p = predict(model, dev)
    bd = best_per_pic(dev, p)
    imgs = np.load(pth("${ONEOCR_HOME}/data/outline/rf4/dev/images.npy"), mmap_mode="r")
    tiles = []
    best = {}
    for i in range(len(dev)):
        pi = int(dev.pic[i])
        if pi not in best or dev.worst[i] < dev.worst[best[pi]]:
            best[pi] = i
    for pi in dev.doc_pics:
        pic = dev.pics[pi]
        if sub not in pic["source"] or pi not in bd or pi not in best or dev.worst[best[pi]] > 0.02 or bd[pi][1] <= 0.02:
            continue
        im = Image.fromarray(np.array(imgs[int(pic["id"])])).convert("RGB")
        d = ImageDraw.Draw(im)
        d.polygon([tuple(v) for v in np.array(pic["truth"]).reshape(4, 2)], outline=(0, 255, 0))
        j = best[pi]
        d.polygon([tuple(v) for v in dev.corners[j].reshape(4, 2)], outline=(60, 120, 255))
        ch = [k for k in np.nonzero(dev.pic == pi)[0] if abs(p[k] - bd[pi][0]) < 1e-9][0]
        d.polygon([tuple(v) for v in dev.corners[ch].reshape(4, 2)], outline=(255, 0, 0))
        d.text((4, 4), f"{dev.worst[ch]:.3f} p={bd[pi][0]:.2f} {pic['source'].split('/')[-1][:14]}", fill=(255, 255, 0))
        tiles.append(im.crop((0, 0, 288, 288)))
        if len(tiles) >= n:
            break
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 290, rows * 290))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * 290, (k // cols) * 290))
    sheet.save(sys.argv[3])
    print(len(tiles), "tiles")


if __name__ == "__main__":
    main()
