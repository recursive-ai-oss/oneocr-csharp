#!/usr/bin/env python3
"""Checks that real display photos meant for training are not in the held-out evaluation sets.

    python3 display_real_overlap.py --eval DIR [DIR ...] --check DIR [DIR ...] [--max-dist 10]

Every image under the --eval directories (pages/ or images/ of an evaluation set) is hashed twice: SHA-256 of the file and a
64-bit difference hash of the decoded picture (9x8 grey, left to right). Every image under the --check directories is compared with
all of them. An exact file match, or a difference-hash distance up to --max-dist, is reported and makes the exit status 1. The
difference hash survives re-encoding and resizing, which is how a photo usually reappears in another dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def dhash(p: Path) -> int:
    with Image.open(p) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def files(roots: list[str]) -> list[Path]:
    out = []
    for r in roots:
        out += [p for p in sorted(Path(r).rglob("*")) if p.suffix.lower() in EXT]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--check", nargs="+", required=True)
    ap.add_argument("--max-dist", type=int, default=10)
    a = ap.parse_args()
    ev = files(a.eval)
    ev_sha = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in ev}
    ev_dh = np.array([dhash(p) for p in ev], dtype=np.uint64)
    bad = 0
    n = 0
    nearest = 64
    for p in files(a.check):
        n += 1
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h in ev_sha:
            print(f"EXACT {p} == {ev_sha[h]}")
            bad += 1
            continue
        x = np.uint64(dhash(p))
        d = np.array([bin(int(v)).count("1") for v in (ev_dh ^ x)])
        nearest = min(nearest, int(d.min()))
        if d.min() <= a.max_dist:
            print(f"NEAR  {p} ~ {ev[int(d.argmin())]} (distance {int(d.min())})")
            bad += 1
    print(f"checked {n} images against {len(ev)} evaluation images: {bad} matches, nearest distance {nearest}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
