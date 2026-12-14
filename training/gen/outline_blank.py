# ruff: noqa: E501
"""Blank sheets for the outline stage: paper with no print at all (a sheet, a receipt roll end, a plain card) on tables of every tone.

A candidate ranker that has only seen printed pages learns "print inside the quad" as part of what a document is, and then throws away an
exact outline of a bare sheet (the classical search finds it, the ranker's score for it is low). These pictures teach the opposite: the
paper's own edge is the evidence. The sheet is clean or lightly shaded (a soft light gradient, a vignette, a faint fold), the table runs from
nearly black to a pale tone close to the paper's own, with a small tail of pale tables where the contrast is slim. Exact corners come from the
homography, as in `gen.outline_easy`, and the output has the same layout (`images.npy`, `corners.npy`, `meta.jsonl`, `manifest.json`), so the
library's candidate dumper reads it unchanged.

    uv run python -m gen.outline_blank make --out DIR --n 4000 --seed 9101 --split train
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from gen import seg7_photo as sp
from gen.outline_scene import ASPECTS, LONG_SIDE, SIZE, _quad_from_rect
from gen.seg7_scene import procedural_background


def blank_sheet(rng: random.Random, nrng: np.random.Generator, paper: tuple[int, int, int]) -> tuple[Image.Image, dict]:
    """An RGBA sheet with no print: paper colour, optional light shading, optional faint fold, alpha = the sheet's shape."""
    kind = rng.choices(["letter", "a4", "receipt", "card"], [0.4, 0.2, 0.25, 0.15])[0]
    if kind == "letter":
        w, h = 560, int(560 * rng.uniform(1.25, 1.32))
    elif kind == "a4":
        w, h = 560, int(560 * 1.414)
    elif kind == "receipt":
        w = rng.randint(300, 400)
        h = int(w * rng.uniform(2.0, 4.5))
    else:
        w = 640
        h = int(w / rng.choice([1.586, 1.42, 1.65]))
    base = np.array(paper, np.float32)
    shade = rng.random() < 0.5
    arr = np.tile(base, (h, w, 1))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if shade:  # light falling across the sheet, a vignette, a faint fold
        ang = rng.uniform(0, 2 * math.pi)
        g = ((xx / w - 0.5) * math.cos(ang) + (yy / h - 0.5) * math.sin(ang)) * rng.uniform(0.03, 0.14)
        arr = arr * (1 + g[..., None])
        if rng.random() < 0.5:
            r2 = ((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2) * 2
            arr = arr * (1 - rng.uniform(0.02, 0.1) * r2)[..., None]
        if rng.random() < 0.3:
            pos = rng.uniform(0.3, 0.7)
            fold = np.exp(-(((yy / h - pos) * h / rng.uniform(2, 5)) ** 2))
            arr = arr * (1 - rng.uniform(0.02, 0.06) * fold)[..., None]
    arr = arr + gaussian_filter(nrng.standard_normal((h, w, 1)).astype(np.float32), 0.8) * rng.uniform(0.3, 2.0)
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    mask = Image.new("L", (w, h), 255)
    if kind == "receipt" and rng.random() < 0.5:  # a torn end, as on the printed receipts
        from PIL import ImageDraw

        md = ImageDraw.Draw(mask)
        for x in range(0, w, 12):
            md.polygon([(x, h), (x + 6, h - 8), (x + 12, h)], fill=0)
    elif kind == "card":
        from PIL import ImageDraw

        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], rng.choice([0, 14, 28, 40]), fill=255)
    im.putalpha(mask)
    return im, {"sheet": kind, "shaded": shade}


def blank_scene(seed: int, idx: int, split: str) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = random.Random(seed * 1_000_003 + idx)
    nrng = np.random.default_rng(seed * 1_000_003 + idx + 7)
    ar = rng.choice(ASPECTS)
    s = LONG_SIDE / max(ar)
    W, H = int(ar[0] * s), int(ar[1] * s)
    paper = tuple(int(c) for c in np.clip(nrng.uniform(226, 255, 3) * np.array([1, 1, rng.uniform(0.9, 1)]), 0, 255))
    # table tone: dark to light, with a tail of pale tables (the paper only 10-35 levels lighter)
    pale_tail = rng.random() < 0.12
    lum = rng.uniform(185, 218) if pale_tail else rng.uniform(8, 185)
    tint = np.array([rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2)])
    if rng.random() < 0.4:  # a textured table (wood, cloth, tile, concrete ...) scaled to the tone
        bg = procedural_background(W, H, nrng, rng).astype(np.float32)
        bg = bg * (lum / max(float(bg.mean()), 1.0))
    else:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        ang = rng.uniform(0, 2 * math.pi)
        grad = ((xx / W - 0.5) * math.cos(ang) + (yy / H - 0.5) * math.sin(ang)) * rng.uniform(0, 0.35)
        bg = lum * tint[None, None, :] * (1 + grad[..., None]) + gaussian_filter(nrng.standard_normal((H, W, 1)).astype(np.float32), 1.0) * rng.uniform(0.5, 4)
    bg = np.clip(bg, 0, 232)
    im, dp = blank_sheet(rng, nrng, paper)
    dw, dh = im.size
    share = rng.uniform(0.33, 0.95)
    tilt = 0.0 if rng.random() < 0.3 else rng.uniform(-15, 15)
    persp = rng.choice([0.0, 0.01, 0.02, 0.04])
    src = np.array([[0, 0], [dw, 0], [dw, dh], [0, dh]], dtype=np.float64)
    dst = src.copy() + nrng.uniform(-persp, persp, (4, 2)) * np.array([dw, dh])
    a = math.radians(tilt)
    r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    dst = (dst - dst.mean(0)) @ r.T
    ext = dst.max(0) - dst.min(0)
    dst = dst * min(share * W / ext[0], share * H / ext[1])
    margin = 0.025
    ext = dst.max(0) - dst.min(0)
    lo_c, hi_c = ext / 2 + margin * np.array([W, H]), np.array([W, H]) - ext / 2 - margin * np.array([W, H])
    ctr = np.where(lo_c < hi_c, [rng.uniform(lo_c[0], max(lo_c[0], hi_c[0])), rng.uniform(lo_c[1], max(lo_c[1], hi_c[1]))], np.array([W, H]) / 2)
    dst = dst - (dst.min(0) + dst.max(0)) / 2 + ctr
    lo, hi = dst.min(0), dst.max(0)
    fit = min(1.0, (1 - 2 * margin) * W / (hi[0] - lo[0]), (1 - 2 * margin) * H / (hi[1] - lo[1]))
    dst = (dst - dst.mean(0)) * fit + dst.mean(0)
    lo, hi = dst.min(0), dst.max(0)
    dst = dst + np.array([max(margin * W - lo[0], 0) + min((1 - margin) * W - hi[0], 0), max(margin * H - lo[1], 0) + min((1 - margin) * H - hi[1], 0)])
    hm = sp.homography(src, dst)
    arr = np.asarray(im, dtype=np.float32)
    warped = sp.warp(arr[..., :3], hm, (W, H), np.zeros(3, np.float32))
    alpha = np.clip(sp.warp(np.repeat(arr[..., 3:4], 3, 2), hm, (W, H), np.zeros(3, np.float32))[..., 0] / 255.0, 0, 1)
    corners = _quad_from_rect(dw, dh, hm).astype(np.float32)
    img = bg
    if rng.random() < 0.6:  # a soft shadow under the sheet: the edge cue on a pale table
        off = nrng.uniform(-1, 1, 2) * rng.uniform(1, 6)
        sh = gaussian_filter(np.roll(np.roll(alpha, int(off[1]), 0), int(off[0]), 1), rng.uniform(2, 6))
        img = img * (1 - 0.35 * rng.uniform(0.3, 1.0) * sh[..., None])
    img = img * (1 - alpha[..., None]) + warped * alpha[..., None]
    sev = rng.choices(["clean", "light", "photo"], [0.45, 0.4, 0.15])[0]
    img, ph = sp.photo(np.clip(img, 0, 255).astype(np.float32), nrng, sev, extent=0.6)
    out = np.full((SIZE, SIZE, 3), 128, dtype=np.uint8)
    out[:H, :W] = np.clip(img, 0, 255).astype(np.uint8)
    area = 0.5 * abs(float((corners[:, 0] * np.roll(corners[:, 1], -1) - np.roll(corners[:, 0], -1) * corners[:, 1]).sum())) / (W * H)
    meta = {"scene": "doc", "doc_kind": "blank", "size": [W, H], "split": split, "kind": "blank", "leaves": False, "blank": True, "tilt": round(tilt, 2),
            "share": round(share, 3), "bg_lum": round(lum, 1), "pale_tail": pale_tail, "area": round(area, 4), "photo": ph, "presence": 1.0, **dp}
    return out, corners / np.array([W, H], dtype=np.float32), meta


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", required=True)
    m.add_argument("--n", type=int, required=True)
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("--split", choices=["train", "val"], default="train")
    a = ap.parse_args()
    seed = a.seed + (0 if a.split == "train" else 7_000_000)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    imgs = np.lib.format.open_memmap(out / "images.npy", mode="w+", dtype=np.uint8, shape=(a.n, SIZE, SIZE, 3))
    cors = np.zeros((a.n, 4, 2), dtype=np.float32)
    with open(out / "meta.jsonl", "w") as mf:
        for i in range(a.n):
            im, c, meta = blank_scene(seed, i, a.split)
            imgs[i], cors[i] = im, c
            mf.write(json.dumps(meta) + "\n")
    imgs.flush()
    np.save(out / "corners.npy", cors)
    (out / "manifest.json").write_text(json.dumps({"generator": "gen.outline_blank", "seed": seed, "split": a.split, "n": a.n, "size": SIZE,
                                                    "sources": "synthetic: blank sheets on procedural and flat tables, exact corners from the homography"}, indent=1))
    print("wrote", a.n, "pictures to", out)


if __name__ == "__main__":
    main()
