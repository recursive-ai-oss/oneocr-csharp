#!/usr/bin/env python3
"""Train / eval split of the real display-photo sources (`training/data/display_real_split.json`).

Real photographs of device displays serve two purposes: an evaluation set that nothing is ever trained on, and a pool of detector (and, where the
labels allow, recognizer) training photos. Both draw on the same sources, so the split is fixed here, once, and written down. Rules:

* The unit of the split is a *group*, never a file: all photos of one physical display (same device and reading, or the same subject / session)
  fall on one side, so a near-duplicate cannot sit in training while its twin is held out.
* A group is held out when `sha256("<source>:<group key>") mod 100 < pct` (`held_out()` below), with `pct` per source in the manifest. The
  function is deterministic, so sources fetched later get the same treatment from the same rule.
* Sources fully listed in the manifest carry explicit `held_out` and `train` file lists; the rule is kept beside them as the way they were made.

    python3 display_real_split.py yuva --root DIR --out SPLIT.json     # (re)build the YUVA EB section
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path


def held_out(source: str, group: str, pct: int) -> bool:
    return int(hashlib.sha256(f"{source}:{group}".encode()).hexdigest(), 16) % 100 < pct


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def yuva(root: Path, pct: int) -> dict:
    """YUVA EB: the same meter display was photographed by day, at night, tilted and blurred, so the folders are conditions, not sessions.
    A group is the set of photos whose digit strings (from the dataset's own digit boxes, leading zeros dropped) differ by at most one edit."""
    coco = json.loads((root / "coco.json").read_text())
    cat = {c["id"]: c["name"].split()[-1] for c in coco["categories"]}
    boxes = collections.defaultdict(list)
    for a in coco["annotations"]:
        boxes[a["image_id"]].append(a)
    files = {int(p.stem): p for p in (root / "img").rglob("*.JPG")}
    value: dict[int, str] = {}
    for im in coco["images"]:
        n = int(re.search(r"-(\d+)\.\w+$", im["file_name"]).group(1))
        if n in files:
            value[n] = "".join(cat[a["category_id"]] for a in sorted(boxes[im["id"]], key=lambda a: a["bbox"][0])).lstrip("0")
    parent = {n: n for n in value}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ns = sorted(value)
    for i, a in enumerate(ns):
        for b in ns[i + 1 :]:
            if min(len(value[a]), len(value[b])) >= 4 and lev(value[a], value[b]) <= 1:
                parent[find(b)] = find(a)
    groups = collections.defaultdict(list)
    for n in ns:
        groups[find(n)].append(n)
    out = {"pct": pct, "groups": {}, "held_out": [], "train": []}
    for g in sorted(groups.values(), key=min):
        key = str(min(g))
        ho = held_out("yuva-eb", key, pct)
        out["groups"][key] = {"files": [f"{files[n].parent.name}/{files[n].name}" for n in g], "held_out": ho}
        (out["held_out"] if ho else out["train"]).extend(f"{files[n].parent.name}/{files[n].name}" for n in g)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    y = sub.add_parser("yuva")
    y.add_argument("--root", type=Path, required=True, help="directory with coco.json and img/ (unzipped RAW IMAGES)")
    y.add_argument("--pct", type=int, default=32)
    y.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = yuva(a.root, a.pct)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(len(res["held_out"]), "held out,", len(res["train"]), "train,", len(res["groups"]), "groups")
