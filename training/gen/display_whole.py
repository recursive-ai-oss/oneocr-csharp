#!/usr/bin/env python3
"""Selects whole-picture crops from a page-scan crop directory (gen.display_scan_crops) for the display window finder.

    python3 -m gen.display_whole --src SCAN/real --out OUT/real [--neg-share 0.3]

A scan directory holds, per photo, the whole picture (`...-t0`) and square tiles of it. The window finder reads a photo once, whole, so it
trains on the whole pictures; tiles that do not touch the display window are kept at `--neg-share` as pictures with no window (a closer
view of a printed label or a button panel, which the finder must not call a display). Files are hard-linked, truth files copied untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--neg-share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=206)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    rng = random.Random(a.seed)
    counts = {}
    for split in ("train", "val"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "truth").mkdir(parents=True, exist_ok=True)
        n_whole = n_neg = 0
        for tf in sorted((src / split / "truth").glob("*.json")):
            t = json.loads(tf.read_text())
            whole = tf.stem.endswith("-t0")
            neg = t.get("window") is None
            if not (whole or (neg and rng.random() < a.neg_share)):
                continue
            img = src / split / "images" / t["image"]
            if not img.exists():
                continue
            dst = out / split / "images" / t["image"]
            if not dst.exists():
                try:
                    os.link(img, dst)
                except OSError:
                    shutil.copy2(img, dst)
            shutil.copy2(tf, out / split / "truth" / tf.name)
            n_whole += whole
            n_neg += neg and not whole
        counts[split] = {"whole": n_whole, "negative_tiles": n_neg}
    (out / "pool.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
