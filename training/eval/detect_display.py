"""Text-line P/R/F1 of detector checkpoints on exact-truth synthetic display panels (validation split of gen.seg7 detpages, ordinary and big readouts).

Usage: uv run python -m eval.detect_display --sets display=DIR,display_big=DIR --checkpoint A.pt [--checkpoint B.pt ...] [--limit N]
Post-processing is the shipped detector's (text threshold 0.3, expand 0.4).
"""

from __future__ import annotations

import argparse
import json

import torch
from PIL import Image

from eval.detect import raw_maps, score_maps
from models.dbnet import DBNetLite
from train.detect_data import load_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    sets = dict(s.split("=", 1) for s in a.sets.split(","))
    recs = {n: load_records(n, None, a.split, {"dir": d})[: a.limit] for n, d in sets.items()}
    for path in a.checkpoint:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = DBNetLite(ck["config"])
        model.load_state_dict(ck["model"])
        model = model.to("cuda").eval()
        for n, rs in recs.items():
            maps = [raw_maps(model, Image.open(r["path"]), "cuda") for r in rs]
            t = score_maps(maps, rs, expand_text=0.4, text_thr=0.3).get("text", {})
            row = {"checkpoint": path, "set": n, "pages": len(rs)}
            row |= {k: round(t.get(k, 0), 3) for k in ("precision", "recall", "f1")}
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
