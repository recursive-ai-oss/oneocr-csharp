"""Display data for the joint detector and recognizer training, and the synthetic dev and tune cuts.

    # device scenes: picture + truth for the detector, 32 px line crops for the recognizer, in one pass (resumable per shard)
    uv run python -m gen.seg7_joint scenes --split train --n 60000 --seed 20269001 --out DIR --jobs 8 [--shard 500]
    # plain display lines at the model height, from the line renderer (decimal points, dates, times, big wide cells, words, hex)
    uv run python -m gen.seg7_joint lines --kind train|dp|ep --n 400000 --seed S --out DIR --jobs 8
    # held-out sets with a per-panel style tag: dev (dev style pocket + held-out print fonts) and tune (its own pocket)
    uv run python -m gen.seg7_joint cut --split dev --per 24 --seed S --out DIR

Scene output under DIR: images/<id>.jpg, truth/<id>.json (lines with quads and role, window, ignore boxes, style tag, optics, camera),
lines-sNN/{clean.u8,labels.jsonl} (recognizer lines at 32 px, already photographed: no further degradation), manifest-sNN.json (counts, hashes).

Label provenance for everything here: the generator's own inputs (text, layout, font choice) carried through the same geometry as the pixels;
no model, dataset or OCR output is involved, and no licensed segment font is used for training (DSEG is evaluation only and appears only in the
dev cut through the existing style sampler).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from data import charset as cs
from gen import seg7 as s7
from gen import seg7_photo as ph
from gen import seg7_scene as sc

# 32 px feeds the document recognizer; the display-only recognizer reads 48 px lines (ONEOCR_LINE_H=48)
OUT_H = int(os.environ.get("ONEOCR_LINE_H", "32"))
BASE = Path(__file__).resolve().parent.parent
_G: dict = {}


def _charset() -> set[str]:
    if "cs" not in _G:
        _G["cs"] = set(cs.load(BASE / "data" / "charset-v1.txt"))
    return _G["cs"]


# ------------------------------------------------------------------------------------------------------------------------------ crops
def engine_crop(gray: np.ndarray, quad, rng: random.Random, turns: int = 0, out_h: int = OUT_H) -> np.ndarray | None:
    """The crop the page reader cuts from a detected line: the line's box straightened, with margins of a fraction of its height (about 1/4 above
    and below, 1/2 at the ends, jittered because a detector box is never exact), scaled to `out_h` rows."""
    q = np.array(quad, dtype=np.float64)
    if turns:
        q = np.roll(q, -turns, axis=0)
    wq, hq = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
    if wq < 6 or hq < 7:
        return None
    mv, mh = hq * 0.25 * rng.uniform(0.4, 1.4), hq * 0.5 * rng.uniform(0.4, 1.4)
    ow, oh = int(round(wq + 2 * mh)), int(round(hq + 2 * mv))
    ux, uy = (q[1] - q[0]) / wq, (q[3] - q[0]) / hq
    src = np.array([q[0] - ux * mh - uy * mv, q[1] + ux * mh - uy * mv, q[2] + ux * mh + uy * mv, q[3] - ux * mh + uy * mv])
    dst = np.array([[0, 0], [ow, 0], [ow, oh], [0, oh]], dtype=np.float64)
    inv = np.linalg.inv(ph.homography(src, dst))
    pil = Image.fromarray(gray)
    crop = pil.transform((ow, oh), Image.PERSPECTIVE, tuple((inv / inv[2, 2]).ravel()[:8]), Image.BICUBIC)
    nw = max(8, round(ow * out_h / oh))
    if nw > 1200:
        return None
    return np.asarray(crop.resize((nw, out_h), Image.BICUBIC), dtype=np.uint8)


# ------------------------------------------------------------------------------------------------------------------------------ scenes
def _scene_task(args):
    idx, split, seed, cats, size, turns = args
    try:
        r = sc.make_scene(seed, idx, split, cats[idx % len(cats)] if cats else None, size=size, turns=turns)
    except Exception as e:  # a bad draw must not stop a shard; counted in the manifest
        return idx, None, repr(e), []
    gray = (r["image"].astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).clip(0, 255).astype(np.uint8)
    rng = random.Random(f"{seed}/{split}/{idx}/crop")
    crops = []
    allowed = _charset()
    for j, ln in enumerate(r["lines"]):
        if not ln["text"] or any(c not in allowed for c in ln["text"]):
            continue
        for rep in range(2 if ln["role"] == "readout" else 1):  # readouts are the rarer text: two crop jitters each
            c = engine_crop(gray, ln["quad"], rng, r["turns_ccw"])
            if c is not None:
                crops.append((ln["text"], c, ln["role"], j))
    return idx, r, None, crops


def build_scenes(split: str, n: int, seed: int, out: Path, jobs: int, shard: int, cats: list[str] | None, size, turns, jpeg_q: int, name: str = "scene",
                 lines: bool = True) -> None:
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")
    t0 = time.time()
    total = 0
    for s0 in range(0, n, shard):
        sidx = s0 // shard
        man = out / f"manifest-s{sidx:03d}.json"
        if man.exists():
            continue
        d = out / f"lines-s{sidx:03d}"
        d.mkdir(exist_ok=True)
        rows, off, errs, stats, nlines = [], 0, [], {}, 0
        idxs = range(s0, min(n, s0 + shard))
        hashes = {}
        with ctx.Pool(jobs) as pool, open(d / "clean.u8.part", "wb") as fb:
            for idx, r, err, crops in pool.imap(_scene_task, [(i, split, seed, cats, size, turns) for i in idxs], chunksize=4):
                if r is None:
                    errs.append(f"{idx}: {err}")
                    continue
                pid = f"{name}-{split}-{idx:07d}"
                ipath = out / "images" / (f"{pid}.jpg" if jpeg_q else f"{pid}.png")
                Image.fromarray(r["image"]).save(ipath, quality=jpeg_q) if jpeg_q else Image.fromarray(r["image"]).save(ipath)
                truth = {"id": pid, "size": r["size"], "lines": r["lines"], "window": r["window"], "window_quad": r["window_quad"], "ignore": r["ignore"], "style": r["style"],
                         "category": r["category"], "layout": r["layout"], "tech": r["tech"], "severity": r["severity"], "turns_ccw": r["turns_ccw"],
                         "optics": r["optics"], "camera": r["camera"], "pocket": r["pocket"],
                         "image": ipath.name, "truth_method": "generator: text, layout and print fonts are the generator's inputs; quads are carried through the camera homography; no OCR"}
                tb = json.dumps(truth, ensure_ascii=False).encode("utf-8")
                (out / "truth" / f"{pid}.json").write_bytes(tb)
                hashes[pid] = hashlib.sha256(ipath.read_bytes()).hexdigest()[:16]
                stats[r["style"].split("/")[0]] = stats.get(r["style"].split("/")[0], 0) + 1
                if lines:
                    for k, (text, c, role, j) in enumerate(crops):
                        fb.write(c.tobytes())
                        rows.append({"id": f"{pid}-l{j}-{k}", "text": text, "off": off, "h": OUT_H, "w": int(c.shape[1]), "rtl": False, "vertical": False, "src": "seg7-scene",
                                     "font": f"{r['tech']}-{role}", "severity": r["severity"]})  # fmt: skip
                        off += c.size
                        nlines += 1
        (d / "clean.u8.part").rename(d / "clean.u8")
        (d / "labels.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
        man.write_text(json.dumps({"split": split, "seed": seed, "shard": sidx, "scenes": len(hashes), "errors": errs[:20], "n_errors": len(errs), "lines": nlines, "categories": stats,
                                   "labels_sha256": hashlib.sha256((d / "labels.jsonl").read_bytes()).hexdigest(), "image_sha256_16": hashes}), encoding="utf-8")
        total += len(hashes)
        print(f"shard {sidx}: {len(hashes)} scenes, {nlines} lines, {len(errs)} errors; {total / (time.time() - t0):.1f} scenes/s", flush=True)


# ------------------------------------------------------------------------------------------------------------------------------ lines
def _line_init(seed: int, split: str):
    s7.OUT_H = OUT_H  # the line renderer scales its crops to this height (the main recognizer's input), not the specialist's 48
    _G["seed"], _G["split"] = seed, split


def _line_task(idx: int):
    try:
        return idx, s7.make_line(_G["seed"], idx, _G["split"])
    except Exception as e:
        return idx, {"error": repr(e)}


def build_lines(kind: str, n: int, seed: int, out: Path, jobs: int, shard: int) -> None:
    split = {"train": "train", "dp": "dp-train", "ep": "ep-train", "dp2": "dp2-train"}[kind]
    name = f"disp_{kind}"
    out.mkdir(parents=True, exist_ok=True)
    allowed = _charset()
    t0, done = time.time(), 0
    for s0 in range(0, n, shard):
        d = out / f"{name}-s{s0 // shard:03d}"
        if (d / "labels.jsonl").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        rows, off, errors, dropped = [], 0, 0, 0
        with mp.get_context("fork").Pool(jobs, initializer=_line_init, initargs=(seed, split)) as pool, open(d / "clean.u8.part", "wb") as fb:
            for idx, r in pool.imap(_line_task, range(s0, min(n, s0 + shard)), chunksize=64):
                if r is None or "error" in r or any(c not in allowed for c in r["text"]):
                    dropped += 1
                    errors += r is not None and "error" in r
                    continue
                g = r["gray"]
                fb.write(g.tobytes())
                rows.append({"id": f"{name}-{idx:07d}", "text": r["text"], "off": off, "h": OUT_H, "w": int(g.shape[1]), "rtl": False, "vertical": False, "src": "seg7",
                             "font": f"{r['style']['kind']}-{r['style']['tech']}-{r['style']['shape']}", "severity": r["severity"]})  # fmt: skip
                off += g.size
        (d / "clean.u8.part").rename(d / "clean.u8")
        (d / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        done += len(rows)
        print(f"{d.name}: {len(rows)} lines ({dropped} dropped, {errors} errors) {done / (time.time() - t0):.0f}/s", flush=True)
    (out / f"{name}.manifest.json").write_text(json.dumps({"generator": "gen.seg7_joint lines", "kind": kind, "split": split, "seed": seed, "n_requested": n, "out_h": OUT_H,
                                                           "label_provenance": "exact-truth procedural segment-display renderer (no fonts, no models)"}, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------------------------ cuts
def build_cut(split: str, per: int, seed: int, out: Path, jobs: int) -> None:
    """The synthetic dev / tune cut: `per` panels in each category, PNG pictures, truth with a `style` tag and the layout of the display eval sets
    (<out>/<category>/{pages,truth}). Panels of the 'turned' category are turned counter-clockwise by 1-3 quarter turns."""
    for ci, cat in enumerate(sc.CATEGORIES):
        d = out / f"seg7-{split}-v2-{cat}"
        build_scenes(split, per, seed + 101 * ci, d, jobs, per, [cat], None, None, 0, name=f"seg7-{split}-v2-{cat}", lines=False)
        (d / "pages").mkdir(exist_ok=True)
        for p in sorted((d / "images").glob("*.png")):  # the eval layout calls the pictures `pages`
            p.rename(d / "pages" / p.name)
        for t in sorted((d / "truth").glob("*.json")):
            (d / "truth" / (t.stem + ".txt")).write_text("\n".join(ln["text"] for ln in json.loads(t.read_text(encoding="utf-8"))["lines"]) + "\n", encoding="utf-8")
        (d / "images").rmdir()
        for f in d.glob("lines-s*"):
            for g in f.iterdir():
                g.unlink()
            f.rmdir()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scenes", "lines", "cut"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--per", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20269001)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--shard", type=int, default=500)
    ap.add_argument("--kind", default="train", choices=["train", "dp", "ep", "dp2"])
    ap.add_argument("--cats", default="", help="comma list of scene categories (default: the training mix)")
    ap.add_argument("--size", default="", help="WxH of the picture (default: drawn)")
    ap.add_argument("--jpeg", type=int, default=90, help="picture JPEG quality; 0 writes PNG")
    ap.add_argument("--no-lines", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    size = tuple(int(v) for v in a.size.split("x")) if a.size else None
    if a.cmd == "scenes":
        # training pictures stay upright (the trainer turns them); only the dev and tune cuts carry quarter turns
        build_scenes(a.split, a.n, a.seed, out, a.jobs, a.shard, [c for c in a.cats.split(",") if c] or None, size, 0 if a.split == "train" else None, a.jpeg, lines=not a.no_lines)
    elif a.cmd == "lines":
        build_lines(a.kind, a.n, a.seed, out, a.jobs, a.shard)
    else:
        build_cut(a.split, a.per, a.seed, out, a.jobs)


if __name__ == "__main__":
    sys.exit(main())
