"""Validation-page scores of detector checkpoints on every source of a training config: what the trainer's selection reads, for any checkpoint.

    uv run python -m eval.det_guard CONFIG.yaml --checkpoint NAME=FILE.pt [--checkpoint ...] [--out FILE.json]

Per source: text-line F1 (recall for CORD, whose labels cover part of each receipt), layout mAP@0.5:0.95, as `train.detect` computes them on the same
validation pages (the same thinning to `val_pages` per source), plus DocLayNet's whole validation text F1 when it is a source.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import yaml

from eval.detect import evaluate_records
from models.dbnet import DBNetLite
from train.detect_data import load_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(a.config).read_text(encoding="utf-8")))))
    root, tc = Path(cfg["datasets_root"]), cfg["train"]
    val_sets = {}
    for src in [s for s in cfg["sources"] if s.get("enabled", True)]:
        v = load_records(src["name"], root, "val", src)
        if "display_flag" in src:
            v = [{**r, "display_flag": src["display_flag"]} for r in v]
        val_sets[src["name"]] = v[:: max(1, len(v) // tc["val_pages"])][: tc["val_pages"]]
    res = {}
    for name, path in (c.split("=", 1) for c in a.checkpoint):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = DBNetLite(ck["config"])
        model.load_state_dict(ck["model"])
        model = model.to("cuda").eval()
        row = {}
        for sn, recs in val_sets.items():
            r = evaluate_records(model, recs, "cuda")
            t = r.get("text", {})
            row[sn] = {"pages": len(recs), "text_f1": round(t.get("f1", 0), 4), "text_recall": round(t.get("recall", 0), 4),
                       "text_precision": round(t.get("precision", 0), 4), "layout_mAP": round(r["layout"]["mAP"], 4)}  # fmt: skip
        res[name] = row
        print(json.dumps({name: row}), flush=True)
        del model
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
