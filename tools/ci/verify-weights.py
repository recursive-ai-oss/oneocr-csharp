#!/usr/bin/env python3
"""Checks the weight files in a directory against every pin in the repository.

    python3 tools/ci/verify-weights.py <directory>          check; a file that fails is deleted
    python3 tools/ci/verify-weights.py --list               print the asset names the pins expect, one per line

The pins are src/OneOcr.Models/models.json, src/OneOcr.Models.Documents/models.json (size and SHA-256) and
src/OneOcr.Models.Family/families.json (SHA-256). Every pinned file is required, the script identifier included.
Exit status 0 when every file is present and matches, 1 otherwise.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]


def pins():
    """(asset name, size or None, sha256) for every pinned weight file."""
    for manifest in ("src/OneOcr.Models/models.json", "src/OneOcr.Models.Documents/models.json"):
        for m in json.load(open(root / manifest))["models"]:
            yield m["asset"], m["bytes"], m["sha256"]
    for f in json.load(open(root / "src/OneOcr.Models.Family/families.json"))["families"]:
        yield f["asset"], None, f["sha256"]


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--list":
        for name, _, _ in pins():
            print(name)
        return 0
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    d = Path(sys.argv[1])
    bad = 0
    for name, size, sha in pins():
        p = d / name
        if not p.is_file():
            print(f"MISSING {name}", file=sys.stderr)
            bad += 1
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        got = h.hexdigest()
        n = p.stat().st_size
        if got != sha or (size is not None and n != size):
            print(f"MISMATCH {name}: {n} bytes, sha256 {got}; pinned {size if size is not None else 'any size'} bytes, {sha}", file=sys.stderr)
            os.remove(p)
            bad += 1
            continue
        print(f"ok {name} {n} {got}")
    return 1 if bad else 0


sys.exit(main())
