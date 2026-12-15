# ruff: noqa: E501
"""Easy synthetic photos for the outline stage: one clean, fully visible sheet, card or receipt on a plain, clearly darker surface.

These are the pictures a document finder must never lose: the paper is light, the surface is a flat dark or mid colour (with a gentle gradient
and a little grain), the document takes from about a third of the frame's width up to nearly the whole frame without touching its edge, with
no tilt or a small one, a light camera chain, no objects, no sleeve. Exact corners come from the homography, as in `gen.outline_scene`, and the
output has the same layout (`images.npy`, `corners.npy`, `meta.jsonl`, `manifest.json`), so the library's candidate dumper reads it unchanged.

    uv run python -m gen.outline_easy make --out DIR --n 400 --seed 8101 --split train
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from gen import seg7_photo as sp
from gen.outline_scene import ASPECTS, KINDS, LONG_SIDE, SIZE, _quad_from_rect, flat_document, font_files


def easy_scene(seed: int, idx: int, split: str) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = random.Random(seed * 1_000_003 + idx)
    nrng = np.random.default_rng(seed * 1_000_003 + idx + 7)
    ar = rng.choice(ASPECTS)
    s = LONG_SIDE / max(ar)
    W, H = int(ar[0] * s), int(ar[1] * s)
    kind = rng.choices(KINDS, [0.3, 0.3, 0.2, 0.2])[0]
    # the surface: a flat colour 60-200 levels below the paper, tinted, with a soft gradient and grain
    lum = rng.uniform(8, 150)
    tint = np.array([rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2)])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    grad = ((xx / W - 0.5) * math.cos(ang) + (yy / H - 0.5) * math.sin(ang)) * rng.uniform(0, 0.35)
    bg = lum * tint[None, None, :] * (1 + grad[..., None]) + gaussian_filter(nrng.standard_normal((H, W, 1)).astype(np.float32), 1.0) * rng.uniform(0.5, 4)
    bg = np.clip(bg, 0, 190)
    paper = tuple(int(c) for c in np.clip(nrng.uniform(228, 255, 3) * np.array([1, 1, rng.uniform(0.92, 1)]), 0, 255))
    im, dp = flat_document(kind, rng, font_files(split), paper, split)
    dw, dh = im.size
    # the document's size: its longest side as a share of the frame's matching side, from a third to nearly all
    share = rng.uniform(0.33, 0.97)
    tilt = 0.0 if rng.random() < 0.3 else rng.uniform(-12, 12)
    persp = rng.choice([0.0, 0.01, 0.02, 0.04])
    src = np.array([[0, 0], [dw, 0], [dw, dh], [0, dh]], dtype=np.float64)
    dst = src.copy() + nrng.uniform(-persp, persp, (4, 2)) * np.array([dw, dh])
    a = math.radians(tilt)
    r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    dst = (dst - dst.mean(0)) @ r.T
    ext = dst.max(0) - dst.min(0)
    dst = dst * min(share * W / ext[0], share * H / ext[1])  # the larger side of the footprint reaches `share` of its frame side
    ext = dst.max(0) - dst.min(0)
    margin = 0.025
    ctr_lo, ctr_hi = ext / 2 + margin * np.array([W, H]), np.array([W, H]) - ext / 2 - margin * np.array([W, H])
    ctr = np.where(ctr_lo < ctr_hi, [rng.uniform(ctr_lo[0], max(ctr_lo[0], ctr_hi[0])), rng.uniform(ctr_lo[1], max(ctr_lo[1], ctr_hi[1]))],
                   np.array([W, H]) / 2)
    dst = dst - (dst.min(0) + dst.max(0)) / 2 + ctr
    # keep a visible margin on every side whatever the share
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
    if rng.random() < 0.5:  # a soft shadow under the sheet
        off = nrng.uniform(-1, 1, 2) * rng.uniform(1, 6)
        sh = gaussian_filter(np.roll(np.roll(alpha, int(off[1]), 0), int(off[0]), 1), rng.uniform(2, 6))
        img = img * (1 - 0.35 * rng.uniform(0.3, 1.0) * sh[..., None])
    img = img * (1 - alpha[..., None]) + warped * alpha[..., None]
    sev = rng.choices(["clean", "light", "photo"], [0.4, 0.45, 0.15])[0]
    img, ph = sp.photo(np.clip(img, 0, 255).astype(np.float32), nrng, sev, extent=0.6)
    out = np.full((SIZE, SIZE, 3), 128, dtype=np.uint8)
    out[:H, :W] = np.clip(img, 0, 255).astype(np.uint8)
    area = 0.5 * abs(float((corners[:, 0] * np.roll(corners[:, 1], -1) - np.roll(corners[:, 0], -1) * corners[:, 1]).sum())) / (W * H)
    meta = {"scene": "doc", "doc_kind": kind, "size": [W, H], "split": split, "kind": kind, "leaves": False, "easy": True, "tilt": round(tilt, 2),
            "share": round(share, 3), "bg_lum": round(lum, 1), "area": round(area, 4), "photo": ph, "presence": 1.0, **dp}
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
            im, c, meta = easy_scene(seed, i, a.split)
            imgs[i], cors[i] = im, c
            mf.write(json.dumps(meta) + "\n")
    imgs.flush()
    np.save(out / "corners.npy", cors)
    (out / "manifest.json").write_text(json.dumps({"generator": "gen.outline_easy", "seed": seed, "split": a.split, "n": a.n, "size": SIZE,
                                                    "sources": "synthetic: flat dark surfaces, rendered documents, open fonts (see data/fonts.yaml)"}, indent=1))
    print("wrote", a.n, "pictures to", out)


if __name__ == "__main__":
    main()
