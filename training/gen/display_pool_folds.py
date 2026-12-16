#!/usr/bin/env python3
"""K-fold split of every real display photograph we hold, and the per-fold training pictures of the display window finder.

    python -m gen.display_pool_folds pool  --out POOL --set NAME=ROOT [...] [--k 4]
    python -m gen.display_pool_folds fold  --pool POOL --base WIN --fold F --out OUT

All real display photographs (the development slices and the real evaluation set) are one pool. A model may train on pool photos only
through folds: the model of fold F is trained without the photographs of fold F and is the only model that scores them. `pool` writes
the pool in one place (`pages/`, `truth/` with a window per photo, ids prefixed by the set they came from) and `folds.json`; `fold`
assembles the training directory of one fold (F = -1: the candidate trained on every fold).

Near-duplicates never cross folds. Photographs of one physical display (burst frames, crops of the same file, rescales) are found by a
64-bit difference hash (Hamming distance <= `--bits`), grouped by union-find, and each group goes to one fold; folds are balanced per
source. The same hash removes, from the base training pictures of each fold, every picture that is a near-duplicate of a photograph of
that fold, so the fold's model has not seen a copy of what it is scored on.

Truth: each photograph's own labels (the dataset's digit boxes where a dataset shipped them, the eye-marked boxes of the evaluation
slices otherwise). A photograph without a window gets the padded union of its readout boxes, as the dataset builders do. Corrections to a
label are made in the pool's truth file and recorded in training/data/display_label_fixes.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def dhash(path: Path) -> int:
    g = ImageOps.exif_transpose(Image.open(path)).convert("L").resize((9, 8), Image.LANCZOS)
    a = np.asarray(g, np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def popcount(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    n = np.zeros(x.shape, np.int64)
    for _ in range(64):
        n += (x & np.uint64(1)).astype(np.int64)
        x >>= np.uint64(1)
    return n


def pad_window(quads: list, size: tuple[int, int]) -> list[float]:
    pts = [p for q in quads for p in q]
    x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
    x1, y1 = max(p[0] for p in pts), max(p[1] for p in pts)
    hh = y1 - y0
    return [x0 - 0.15 * hh, y0 - 0.25 * hh, x1 + 0.15 * hh, y1 + 0.25 * hh]


def clip(win: list[float], size: tuple[int, int]) -> list[float]:
    return [max(0.0, win[0]), max(0.0, win[1]), min(float(size[0]), win[2]), min(float(size[1]), win[3])]


def find_sets(root: Path):
    """(images dir, truth dir) pairs under a root: `pages|images` + `truth`, directly or one level down."""
    for base in [root, *sorted(p for p in root.iterdir() if p.is_dir())]:
        t = base / "truth"
        for img in ("pages", "images"):
            if t.is_dir() and (base / img).is_dir():
                yield base / img, t
                break


def cmd_pool(a) -> None:
    out = Path(a.out)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    recs = []
    for spec in a.set:
        name, root = spec.split("=", 1)
        for imgd, trd in find_sets(Path(root)):
            for tf in sorted(trd.glob("*.json")):
                t = json.loads(tf.read_text(encoding="utf-8"))
                if not t.get("lines"):
                    continue
                cands = [p for p in imgd.glob(t["id"] + ".*") if p.suffix.lower() in EXTS]
                if not cands:
                    continue
                src = cands[0]
                pid = f"{name}__{t['id']}"
                dst = out / "pages" / f"{pid}{src.suffix.lower()}"
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
                im = Image.open(src)
                size = im.size
                quads = [ln["quad"] for ln in t["lines"]]
                win = t.get("window") or pad_window(quads, size)
                tr = {
                    "id": pid, "image": dst.name, "pool": name, "source": t.get("source", name), "size": list(size),
                    "lines": [{"quad": ln["quad"], **({"text": ln["text"]} if ln.get("text") else {})} for ln in t["lines"]],
                    "ignore": t.get("ignore", []), "window": clip(win, size),
                }  # fmt: skip
                (out / "truth" / f"{pid}.json").write_text(json.dumps(tr), encoding="utf-8")
                recs.append((pid, tr["source"], name, dhash(dst)))
    n = len(recs)
    arr = np.array([r[3] for r in recs], dtype=np.uint64)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        d = popcount(arr[i + 1 :] ^ arr[i])
        for j in np.nonzero(d <= a.bits)[0]:
            parent[find(i)] = find(i + 1 + int(j))
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    counts = {f: {} for f in range(a.k)}
    totals = [0] * a.k
    fold_of = {}
    for g in sorted(groups.values(), key=lambda g: (-len(g), recs[g[0]][0])):
        src = recs[g[0]][1]
        f = min(range(a.k), key=lambda f: (counts[f].get(src, 0), totals[f], f))
        counts[f][src] = counts[f].get(src, 0) + len(g)
        totals[f] += len(g)
        for i in g:
            fold_of[recs[i][0]] = f
    meta = {
        "k": a.k, "near_duplicate_bits": a.bits, "hash": "dhash64",
        "photos": {r[0]: {"fold": fold_of[r[0]], "source": r[1], "pool": r[2], "dhash": f"{r[3]:016x}"} for r in recs},
        "per_fold_source": {str(f): counts[f] for f in range(a.k)},
        "groups": sum(1 for _ in groups),
    }  # fmt: skip
    (out / "folds.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(n, "photos", len(groups), "near-duplicate groups; per fold:", totals)
    for f in range(a.k):
        print(f, counts[f])


STEM = re.compile(r"^(?P<p>.+?)(-r\d+)?-t\d+$")


def base_photo(stem: str) -> str:
    stem = stem[4:] if stem.startswith("far-") else stem
    m = STEM.match(stem)
    return m.group("p") if m else stem


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def run(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True)


def cmd_fold(a) -> None:
    pool, base, out = Path(a.pool), Path(a.base), Path(a.out)
    meta = json.loads((pool / "folds.json").read_text())
    held = [pid for pid, m in meta["photos"].items() if m["fold"] == a.fold]
    train = [pid for pid, m in meta["photos"].items() if m["fold"] != a.fold]
    hh = np.array([int(meta["photos"][p]["dhash"], 16) for p in held], dtype=np.uint64)
    out.mkdir(parents=True, exist_ok=True)
    report = {"fold": a.fold, "held_out": len(held), "pool_train": len(train), "removed_base_photos": {}}
    # base pictures: drop every photograph that is a near-duplicate of a held-out one (all its tiles and zoomed copies with it)
    for name in ("real", "ai"):
        dup: set[str] = set()
        for split in ("train", "val"):
            for tf in sorted((base / name / split / "truth").glob("*.json")):
                if not tf.stem.endswith("-t0") or not len(hh):
                    continue
                t = json.loads(tf.read_text())
                p = base / name / split / "images" / t["image"]
                if p.exists() and (popcount(hh ^ np.uint64(dhash(p))) <= meta["near_duplicate_bits"]).any():
                    dup.add(base_photo(tf.stem))
        report["removed_base_photos"][name] = len(dup)
        for d in (name, name + "-far"):
            for split in ("train", "val"):
                for sub in ("images", "truth"):
                    (out / d / split / sub).mkdir(parents=True, exist_ok=True)
                    for f in (base / d / split / sub).glob("*"):
                        if base_photo(f.stem) not in dup:
                            link(f, out / d / split / sub / f.name)
    for d in ("docs", "scene"):
        if not (out / d).exists():
            (out / d).symlink_to(base / d)
    if a.ai_scene and not (out / "ai-scene").exists():
        # generated in-scene device pictures belong to no fold: every model trains on them
        (out / "ai-scene").symlink_to(Path(a.ai_scene))
    # pool photographs of the other folds: whole picture + window-free tiles, and zoomed-out copies. `eye` is the part of them whose boxes
    # were marked by eye on the evaluation slices (the hard, in-scene photographs), cut again so a run can give it its own share.
    eye_sources = ("wikimedia_commons", "datacluster_thermometers")
    groups = {"pool": train, "eye": [p for p in train if meta["photos"][p]["source"] in eye_sources]}
    for name, pids in groups.items():
        if a.only and name not in a.only:
            continue
        sc = out / f"_{name}scene"
        for sub in ("images", "truth"):
            (sc / "train" / sub).mkdir(parents=True, exist_ok=True)
        for pid in pids:
            t = json.loads((pool / "truth" / f"{pid}.json").read_text())
            link(pool / "pages" / t["image"], sc / "train" / "images" / t["image"])
            (sc / "train" / "truth" / f"{pid}.json").write_text(json.dumps(t))
        run("gen.display_scan_crops", "--out", str(out / f"_{name}scan"), "--display", f"{name}={sc}:100000", "--pos", "0", "--neg", "2")
        run("gen.display_whole", "--src", str(out / f"_{name}scan"), "--out", str(out / name), "--neg-share", "0.5")
        run(
            "gen.display_far_scenes",
            "--src",
            str(out / name),
            "--out",
            str(out / f"{name}-far"),
            "--scale-min",
            "0.3",
            "--scale-max",
            "0.65",
            "--seed",
            "208",
        )
        shutil.rmtree(out / f"_{name}scan")
        shutil.rmtree(sc)
    report["pool_pictures"] = {
        d: len(list((out / d / "train" / "truth").glob("*.json")))
        for d in ("real", "real-far", "pool", "pool-far", "eye", "eye-far", "ai", "docs", "scene")
    }
    (out / "fold.json").write_text(json.dumps({**report, "held_out_ids": held}, indent=1))
    print(json.dumps(report))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--out", required=True)
    p.add_argument("--set", action="append", required=True)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--bits", type=int, default=10)
    f = sub.add_parser("fold")
    f.add_argument("--pool", required=True)
    f.add_argument("--base", required=True)
    f.add_argument("--fold", type=int, required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--ai-scene", help="scene-layout directory of generated in-scene device pictures, linked as `ai-scene`")
    f.add_argument("--only", nargs="+", help="build only these pool groups (pool, eye)")
    a = ap.parse_args()
    (cmd_pool if a.cmd == "pool" else cmd_fold)(a)


if __name__ == "__main__":
    main()
