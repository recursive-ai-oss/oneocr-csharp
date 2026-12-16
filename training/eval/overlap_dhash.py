#!/usr/bin/env python3
"""Near-duplicate check between two sets of pictures by difference hash (64 bits, resize-invariant).

    python -m eval.overlap_dhash --a DIR [DIR ...] --b DIR [DIR ...] [--max-bits 6]

Prints, per directory of A, how many pictures have a picture in B within `--max-bits` differing bits. Used to show that the held-out
display slices do not appear (as copies, crops of the same file or rescales) in a training pool.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def dhash(path: Path) -> int:
    g = Image.open(path).convert("L").resize((9, 8), Image.LANCZOS)
    a = np.asarray(g, np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def images(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in EXTS and not p.is_dir())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--max-bits", type=int, default=6)
    ap.add_argument("--list", help="write the names of the pictures of A that have a near-duplicate in B to this file")
    a = ap.parse_args()
    hb = []
    for d in a.b:
        hb += [dhash(p) for p in images(Path(d))]
    arr = np.array(hb, dtype=np.uint64)
    print(f"B: {len(arr)} pictures")
    total = hit = 0
    dup_names = []
    for d in a.a:
        n = h = 0
        for p in images(Path(d)):
            x = np.uint64(dhash(p))
            dist = np.array([bin(int(v)).count("1") for v in (arr ^ x)])
            n += 1
            if (dist <= a.max_bits).any():
                h += 1
                dup_names.append(p.stem)
        total += n
        hit += h
        print(f"{d}: {n} pictures, {h} within {a.max_bits} bits of a B picture")
    print(f"total {total}, near-duplicates {hit}")
    if a.list:
        Path(a.list).write_text("\n".join(dup_names) + "\n")


if __name__ == "__main__":
    main()
