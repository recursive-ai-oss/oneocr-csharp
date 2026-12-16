"""Contact sheet of augmented detector training samples with their text-line quads drawn, to look at before a run.

    uv run python -m train.detect_samples CONFIG.yaml SOURCE OUT.png [--n 8] [--seed 1]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from train.detect_data import DetDataset, load_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(a.config).read_text(encoding="utf-8")))))
    src = next(s for s in cfg["sources"] if s["name"] == a.source)
    recs = load_records(src["name"], Path(cfg["datasets_root"]), "train", src)
    extra = {k: src[k] for k in ("faint_p", "marks_p", "rot_p", "display_flag", "tilt_p", "tilt_deg", "scale") if k in src}
    recs = [{**r, **extra} for r in recs]
    ds = DetDataset(recs, cfg["size"], True, a.seed, tuple(cfg["scale"]), cfg["rot_p"], n_classes=cfg["model"]["classes"])
    rng = np.random.default_rng(a.seed)
    tiles = []
    for k in range(a.n):
        item = ds[(int(rng.integers(len(recs))), k)]
        img = Image.fromarray(item["image"][0].numpy()).convert("RGB")
        prob = item["prob"][0].numpy()
        ov = Image.fromarray((prob > 0.5).astype(np.uint8) * 255).resize(img.size, Image.NEAREST)
        red = Image.new("RGB", img.size, (255, 0, 0))
        img = Image.composite(red, img, ov.point(lambda v: v // 2))
        d = ImageDraw.Draw(img)
        d.text((6, 6), f"orient {int(item['orient'])}", fill=(0, 0, 255))
        tiles.append(img.resize((512, 512)))
    cols = 4
    sheet = Image.new("RGB", (512 * cols, 512 * ((len(tiles) + cols - 1) // cols)), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 512, (i // cols) * 512))
    sheet.save(a.out)


if __name__ == "__main__":
    main()
