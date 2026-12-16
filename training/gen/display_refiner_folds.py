#!/usr/bin/env python3
"""Per-fold training pictures of the display refiner, over the same folds as the window finder (gen.display_pool_folds).

    python -m gen.display_refiner_folds fold --pool POOL --base WIN --fold F --out OUT [--cache FILE]

The refiner reads a window the finder proposed: the window grown by a margin, scaled to 512 pixels on its long side. The model of fold F is
trained without the photographs of fold F and without any base picture that is a near-duplicate of one of them (64-bit difference hash, the
folds' own distance), and starts from our own 0.3.0 detector weights, so nothing it was scored on reached it through an earlier stage.
F = -1 builds the candidate trained on every fold.

Directories written under OUT (each `train|val/{images,truth}`, scene layout):
  pool        window crops of the pool photographs of the other folds, with the pool's own readout boxes (the boxes the dataset shipped, or
              the ones marked by eye on the evaluation slices). Extra copies vary the margin and the edges, and some are cut wide, like a
              finder window that took in the scene around the display.
  pool-scan   the whole picture and two window-free tiles of those photographs: pictures on which a reader must stay quiet
  real        window crops of the other real photographs (whole pictures of `WIN/real`), near-duplicates of the fold removed
  real-neg    window-free tiles of those photographs
  ai          window crops of generated device photographs (WIN/ai)
  scene       window crops of synthetic device scenes (WIN/scene)
  docs        document pages and receipts with no display (WIN/docs), linked
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from gen.display_pool_folds import base_photo, dhash, link, popcount


SCENE_SOURCES = {"wikimedia_commons", "datacluster_thermometers"}


def run(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True)


def cached_hashes(paths: list[Path], cache: Path | None) -> dict[str, int]:
    known: dict[str, int] = {}
    if cache and cache.exists():
        known = {k: int(v, 16) for k, v in json.loads(cache.read_text()).items()}
    todo = [p for p in paths if str(p) not in known]
    for i, p in enumerate(todo):
        known[str(p)] = dhash(p)
        if i % 2000 == 0:
            print("hashed", i, "of", len(todo), flush=True)
    if cache and todo:
        cache.write_text(json.dumps({k: f"{v:016x}" for k, v in known.items()}))
    return known


def scene_dir(dst: Path, items: list[tuple[Path, Path]], split: str = "train") -> None:
    """A scene-layout directory of (image, truth file) pairs, images hard-linked."""
    for sub in ("images", "truth"):
        (dst / split / sub).mkdir(parents=True, exist_ok=True)
    for img, tf in items:
        t = json.loads(tf.read_text())
        link(img, dst / split / "images" / img.name)
        t["image"] = img.name
        (dst / split / "truth" / tf.name).write_text(json.dumps(t))


def whole_pictures(base: Path, name: str, split: str) -> list[tuple[Path, Path]]:
    """The whole-picture entries (`-t0`) of a base directory that carry a display window."""
    out = []
    for tf in sorted((base / name / split / "truth").glob("*-t0.json")):
        t = json.loads(tf.read_text())
        img = base / name / split / "images" / t["image"]
        if t.get("window") and t.get("lines") and img.exists():
            out.append((img, tf))
    return out


def build_panels(pool: Path, base: Path, meta: dict, fold: int, out: Path, n: int, cache: Path | None) -> int:
    """Multi-readout panels (gen.display_panels) from the readouts of the other folds' pool photographs and of the base real pictures that are
    not near-duplicates of the held-out fold."""
    held = [p for p, m in meta["photos"].items() if m["fold"] == fold]
    hh = np.array([int(meta["photos"][p]["dhash"], 16) for p in held], dtype=np.uint64)
    bits = meta["near_duplicate_bits"]
    src = out / "_psrc"
    items = [(pool / "pages" / json.loads((pool / "truth" / f"{p}.json").read_text())["image"], pool / "truth" / f"{p}.json")
             for p, m in meta["photos"].items() if m["fold"] != fold]  # fmt: skip
    scene_dir(src / "pool", items)
    for split in ("train", "val"):
        real = whole_pictures(base, "real", split)
        if len(hh):
            hashes = cached_hashes([i for i, _ in real], cache)
            real = [it for it in real if not (popcount(hh ^ np.uint64(hashes[str(it[0])])) <= bits).any()]
        scene_dir(src / "real", real, split)
    run("gen.display_panels", "--src", f"{src / 'pool'}:{src / 'real'}", "--out", str(out / "panel-scene"), "--n", str(n), "--seed", str(9300 + fold))
    run("gen.display_crops", "--src", f"{out / 'panel-scene'}:3", "--out", str(out / "panel"), "--wide-p", "0.5", "--wide-max", "3.0", "--seed", "9204")
    shutil.rmtree(src)
    shutil.rmtree(out / "panel-scene")
    return len(list((out / "panel" / "train" / "truth").glob("*.json")))


def cmd_panels(a) -> None:
    meta = json.loads((Path(a.pool) / "folds.json").read_text())
    print("panel pictures", build_panels(Path(a.pool), Path(a.base), meta, a.fold, Path(a.out), a.n, Path(a.cache) if a.cache else None))


def cmd_fold(a) -> None:
    pool, base, out = Path(a.pool), Path(a.base), Path(a.out)
    meta = json.loads((pool / "folds.json").read_text())
    held = [p for p, m in meta["photos"].items() if m["fold"] == a.fold]
    train = [p for p, m in meta["photos"].items() if m["fold"] != a.fold]
    hh = np.array([int(meta["photos"][p]["dhash"], 16) for p in held], dtype=np.uint64)
    bits = meta["near_duplicate_bits"]
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_src"
    report = {"fold": a.fold, "held_out": len(held), "pool_train": len(train), "removed_base_photos": {}, "pictures": {}}

    # pool photographs of the other folds
    items = []
    for pid in train:
        t = json.loads((pool / "truth" / f"{pid}.json").read_text())
        items.append((pool / "pages" / t["image"], pool / "truth" / f"{pid}.json"))
    if a.wide_max > 1.2:
        # in-scene readouts (a display on a device in a room, several readouts per photograph) are the ones a finder window takes in whole: they get
        # their own directory with many wide copies; every other pool photograph keeps its copies with a share of wide ones
        hard = [it for it, pid in zip(items, train) if meta["photos"][pid]["source"] in SCENE_SOURCES]
        items = [it for it, pid in zip(items, train) if meta["photos"][pid]["source"] not in SCENE_SOURCES]
        scene_dir(work / "pool-scene", hard)
        run("gen.display_crops", "--src", f"{work / 'pool-scene'}:{a.scene_copies}", "--out", str(out / "pool-scene"), "--wide-p", "0.7",
            "--wide-max", str(a.wide_max), "--seed", "9203")  # fmt: skip
    scene_dir(work / "pool", items)
    run("gen.display_crops", "--src", f"{work / 'pool'}:{a.pool_copies}", "--out", str(out / "pool"), "--wide-p", str(a.wide_p), "--wide-max",
        str(a.wide_max), "--seed", "9201")  # fmt: skip
    run(
        "gen.display_scan_crops", "--out", str(out / "pool-scan"), "--display", f"pool={work / 'pool'}:100000",
        "--pos", "0", "--neg", "2",
    )  # fmt: skip

    # generated pictures of devices in real-looking surroundings with several readouts each (gen.display_scene_ai, label.scene_chain): training
    # pictures for every fold, since no pool photograph is among them; cut as wide finder windows and as whole-picture scan crops
    if a.ai_scene:
        ai_root = Path(a.ai_scene)
        for split in ("train", "val"):
            its = []
            for tf in sorted((ai_root / split / "truth").glob("*.json")):
                t = json.loads(tf.read_text())
                if t.get("window") and t.get("lines"):
                    its.append((ai_root / split / "images" / t["image"], tf))
            scene_dir(work / "ai-scene", its, split)
        run("gen.display_crops", "--src", f"{work / 'ai-scene'}:{a.ai_copies}", "--out", str(out / "ai-scene"), "--wide-p", "0.7", "--wide-max",
            str(a.wide_max), "--seed", "9205")  # fmt: skip
        run("gen.display_scan_crops", "--out", str(out / "ai-scene-scan"), "--display", f"aiscene={work / 'ai-scene'}:100000", "--pos", "1",
            "--neg", "2")  # fmt: skip

    # base photographs: drop the near-duplicates of the held-out fold, then cut windows
    cache = Path(a.cache) if a.cache else None
    dropped: set[str] = set()
    for name, copies, cap in (("real", a.real_copies, 0), ("ai", 1, a.ai_cap), ("scene", 1, a.scene_cap)):
        for split in ("train", "val"):
            items = whole_pictures(base, name, split)
            if len(hh):
                hashes = cached_hashes([i for i, _ in items], cache)
                keep = [it for it in items if not (popcount(hh ^ np.uint64(hashes[str(it[0])])) <= bits).any()]
            else:
                keep = items
            if name == "real":
                dropped |= {base_photo(i.stem) for i, _ in items} - {base_photo(i.stem) for i, _ in keep}
            report["removed_base_photos"].setdefault(name, 0)
            report["removed_base_photos"][name] += len(items) - len(keep)
            if cap and split == "train" and len(keep) > cap:
                keep = random.Random(77).sample(keep, cap)
            scene_dir(work / name, keep, split)
        run("gen.display_crops", "--src", f"{work / name}:{copies}", "--out", str(out / name), "--wide-p", "0.2", "--seed", "9202")

    # window-free tiles of the real photographs, except those of a photograph that is a near-duplicate of the held-out fold
    for split in ("train", "val"):
        for sub in ("images", "truth"):
            (out / "real-neg" / split / sub).mkdir(parents=True, exist_ok=True)
        for tf in sorted((base / "real" / split / "truth").glob("*.json")):
            t = json.loads(tf.read_text())
            if t.get("window") or base_photo(tf.stem) in dropped:
                continue
            img = base / "real" / split / "images" / t["image"]
            link(img, out / "real-neg" / split / "images" / img.name)
            shutil.copy2(tf, out / "real-neg" / split / "truth" / tf.name)

    for d in ("docs",):
        if not (out / d).exists():
            (out / d).symlink_to(base / d)
    shutil.rmtree(work)
    if a.panels:
        report["panel_pictures"] = build_panels(pool, base, meta, a.fold, out, a.panels, cache)
    for d in ("pool", "pool-scene", "panel", "pool-scan", "ai-scene", "ai-scene-scan", "real", "real-neg", "ai", "scene", "docs"):
        if not (out / d).exists():
            continue
        report["pictures"][d] = {
            sp: len(list((out / d / sp / "truth").glob("*.json"))) for sp in ("train", "val") if (out / d / sp / "truth").is_dir()
        }
    (out / "fold.json").write_text(json.dumps({**report, "held_out_ids": held}, indent=1))
    print(json.dumps(report))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fold")
    f.add_argument("--pool", required=True)
    f.add_argument("--base", required=True, help="the finder's base pictures: real, ai, scene, docs (gen/make_display_windows.sh)")
    f.add_argument("--fold", type=int, required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--cache", help="JSON file that keeps the difference hashes of the base pictures between folds")
    f.add_argument("--pool-copies", type=int, default=5)
    f.add_argument("--wide-p", type=float, default=0.3)
    f.add_argument("--wide-max", type=float, default=1.2, help="above 1.2 the in-scene photographs get their own wide copies")
    f.add_argument("--panels", type=int, default=0, help="number of multi-readout panel compositions (gen.display_panels); 0 for none")
    f.add_argument("--scene-copies", type=int, default=12)
    f.add_argument("--ai-scene", help="scene-layout directory of generated in-scene device pictures (train/val images and truth)")
    f.add_argument("--ai-copies", type=int, default=6)
    f.add_argument("--real-copies", type=int, default=2)
    f.add_argument("--ai-cap", type=int, default=4000)
    f.add_argument("--scene-cap", type=int, default=2000)
    pn = sub.add_parser("panels", help="add the panel pictures to a fold directory built without them")
    pn.add_argument("--pool", required=True)
    pn.add_argument("--base", required=True)
    pn.add_argument("--fold", type=int, required=True)
    pn.add_argument("--out", required=True)
    pn.add_argument("--cache")
    pn.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    cmd_panels(a) if a.cmd == "panels" else cmd_fold(a)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
