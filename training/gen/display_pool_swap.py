#!/usr/bin/env python3
"""Rebuilds a detector pool with one real source's photos replaced by a corrected conversion of the same source.

    python3 -m gen.display_pool_swap --pool OLD --replace NEW_CONVERSION --prefix yw- --copies 2 --out DIR

DIR/real/{train,val} is OLD/real with every photo whose id starts with PREFIX left out (repeat copies `-rN` included) and the photos of
NEW_CONVERSION/{train,val} added, `--copies` times each under ids `ID`, `ID-r1`, ... (a small source is repeated so that it is not lost
among thousands of others, as gen.display_real_pool does). DIR/ai is a link to OLD/ai. Images are hard-linked. Truth files are the
converter's, copied as written.
The held-out photos (the conversion's `dev` split) are never added.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--replace", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    old, new, out = Path(a.pool), Path(a.replace), Path(a.out)
    counts = {"kept": 0, "dropped": 0, "added": 0}
    for split in ("train", "val"):
        for tf in sorted((old / "real" / split / "truth").glob("*.json")):
            if tf.stem.startswith(a.prefix):
                counts["dropped"] += 1
                continue
            t = json.loads(tf.read_text())
            img = next(iter((old / "real" / split / "images").glob(t["id"] + ".*")), None)
            if img is None:
                img = old / "real" / split / "images" / t["image"]
            link(img, out / "real" / split / "images" / img.name)
            link(tf, out / "real" / split / "truth" / tf.name)
            counts["kept"] += 1
        for tf in sorted((new / split / "truth").glob("*.json")):
            t = json.loads(tf.read_text())
            img = next(iter((new / split / "images").glob(t["id"] + ".*")))
            for k in range(a.copies):
                pid = t["id"] if k == 0 else f"{t['id']}-r{k}"
                nt = dict(t, id=pid)
                if "image" in t:
                    nt["image"] = pid + img.suffix
                link(img, out / "real" / split / "images" / (pid + img.suffix))
                (out / "real" / split / "truth").mkdir(parents=True, exist_ok=True)
                (out / "real" / split / "truth" / f"{pid}.json").write_text(json.dumps(nt))
                counts["added"] += 1
    ai = out / "ai"
    if not ai.exists():
        ai.symlink_to((old / "ai").resolve())
    (out / "pool.json").write_text(json.dumps(counts))
    print(counts)


if __name__ == "__main__":
    main()
