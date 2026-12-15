"""Synthetic photos of a document lying on something, with exact corner truth for the document outline model.

A document (ID card, receipt, letter, invoice) is drawn flat, then placed in a scene through a homography, so its four corners are known
exactly: the homography maps them. The scene adds what makes outlines hard in real photos: a background close to the paper colour, drop
shadows, a plastic sleeve around a card (a second, misleading edge with glare), hands and objects over edges and corners, documents that
leave the frame, other rectangles that are not the document, and the camera chain from `gen.seg7_photo` (backlight, glare, blur, noise,
JPEG). Pictures that are only a page (full frame) or only a background are negatives.

    uv run python -m gen.outline_scene make --out DIR --n 30000 --seed 1 --split train --workers 16
    uv run python -m gen.outline_scene sheet --data DIR --out sheet.png      # contact sheet with the truth quads drawn

Output: `images.npy` uint8 [N, S, S, 3] (the scene at its own aspect, long side S = 288, top-left in a neutral grey square), `corners.npy` float32 [N, 4, 2] (x, y as fractions of the
image, in document order top-left, top-right, bottom-right, bottom-left of the flat page; may lie outside 0..1), `meta.jsonl` (one
record per picture: kind, presence, original size, every drawn parameter), `manifest.json` (config, seed, split, git commit, counts).
`presence` is 1 when the document is visible and takes 2-90 % of the frame, else 0 (the library treats a page that fills the frame as
"no outline"). Fonts for the text come from the licence-checked pool: split `train` draws from the training families, `val` from the
held-out ones, and the two splits use disjoint seed ranges and different background and document-style parameter ranges.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from gen import seg7_photo as sp

SIZE = 288  # stored array side; the long side of every scene (the model canvas is 320 with a 16 px margin)
LONG_SIDE = 288
ASPECTS = [(4, 3), (3, 4), (16, 9), (9, 16), (1, 1), (3, 2), (2, 3), (5, 4)]
KINDS = ["card", "receipt", "letter", "invoice"]
WORDS = ("account statement total amount date number name address city street invoice customer item quantity price tax subtotal balance "
         "payment due reference order date of birth expires issued licence class holder signature department office report notice "
         "thank you store cashier visa change cash card terms page").split()


# ------------------------------------------------------------------------------------------------------------------ fonts
def font_files(split: str) -> list[str]:
    root = Path(os.environ.get("ONEOCR_FONT_ROOT", "fonts-cache"))
    try:
        from gen.seg7_scene import label_font_files

        files = list(label_font_files("train" if split == "train" else "val"))
    except Exception:  # no font pool on this machine: documents get bars instead of text
        files = []
    return [f for f in files if Path(f).exists()] if root.exists() else []


_FONTS: dict = {}


def get_font(path: str, size: int):
    k = (path, size)
    if k not in _FONTS:
        _FONTS[k] = ImageFont.truetype(path, size)
    return _FONTS[k]


# ------------------------------------------------------------------------------------------------------------------ flat documents
def _text(d: ImageDraw.ImageDraw, xy, s: str, size: int, fill, fonts: list[str], rng: random.Random, maxw: int) -> int:
    """One line of text, or a grey bar of the same footprint when no font is available. Returns the line height."""
    x, y = xy
    if fonts:
        f = get_font(rng.choice(fonts), max(6, size))
        while s and d.textlength(s, font=f) > maxw:
            s = s[: -max(1, len(s) // 8)]
        d.text((x, y), s, fill=fill, font=f)
        return int(size * 1.25)
    w = min(maxw, int(len(s) * size * 0.55))
    d.rectangle([x, y + size * 0.2, x + w, y + size * 0.8], fill=tuple(int(0.5 * c + 0.5 * 200) for c in fill))
    return int(size * 1.25)


def _line(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS).capitalize() if rng.random() < 0.4 else rng.choice(WORDS) for _ in range(n))


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def flat_lookalike(kind: str, rng: random.Random, fonts: list[str]) -> Image.Image:
    """A flat object that has a document's rectangular edges and is not one: a keyboard, a screen, a book cover."""
    if kind == "keyboard":
        w, h = 640, int(640 * rng.uniform(0.3, 0.5))
        body = rng.choice([(30, 30, 34), (225, 225, 228), (70, 72, 80), (190, 190, 195)])
        im = Image.new("RGBA", (w, h), body + (255,))
        d = ImageDraw.Draw(im)
        rows = rng.randint(4, 6)
        kh = (h - 20) / rows
        keyc = tuple(int(min(255, max(0, c + rng.choice([-28, 28])))) for c in body)
        for r in range(rows):
            x = 10 + rng.randint(0, 12)
            while x < w - 30:
                kw = rng.choice([kh * 0.9, kh * 0.9, kh * 0.9, kh * 1.5, kh * 2.2])
                d.rounded_rectangle([x, 10 + r * kh + 2, min(w - 10, x + kw), 10 + (r + 1) * kh - 3], 6, fill=keyc)
                x += kw + 4
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], 10, fill=255)
        im.putalpha(mask)
        return im
    if kind == "screen":
        w, h = 640, int(640 * rng.choice([0.5625, 0.625, 0.75]))
        im = Image.new("RGBA", (w, h), (18, 18, 20, 255))
        d = ImageDraw.Draw(im)
        inner = tuple(int(c) for c in np.random.default_rng(rng.randint(0, 1 << 30)).uniform(30, 250, 3))
        d.rectangle([14, 14, w - 14, h - 14], fill=inner)
        for _ in range(rng.randint(0, 8)):
            y = rng.randint(20, h - 40)
            d.rectangle([rng.randint(20, w // 2), y, rng.randint(w // 2, w - 20), y + rng.randint(6, 30)], fill=tuple(int(c * rng.uniform(0.4, 1.2)) % 256 for c in inner))
        return im
    w, h = 560, int(560 * rng.uniform(1.25, 1.5))  # book cover
    col = tuple(int(c) for c in np.random.default_rng(rng.randint(0, 1 << 30)).uniform(20, 235, 3))
    im = Image.new("RGBA", (w, h), col + (255,))
    d = ImageDraw.Draw(im)
    y = int(h * 0.12)
    for _ in range(rng.randint(1, 3)):
        y += _text(d, (int(w * 0.1), y), _line(rng, 2).upper(), int(w * 0.08), (240, 240, 240) if sum(col) < 380 else (20, 20, 20), fonts, rng, int(w * 0.8))
    return im


def flat_document(kind: str, rng: random.Random, fonts: list[str], paper_tint: tuple[int, int, int], style: str) -> tuple[Image.Image, dict]:
    """A flat document on a transparent canvas: returns (RGBA image, parameters). The alpha channel is the page shape."""
    p: dict = {"kind": kind}
    if kind in ("keyboard", "screen", "book"):
        return flat_lookalike(kind, rng, fonts), p
    ink = (rng.randint(5, 60),) * 3 if rng.random() < 0.85 else (rng.randint(10, 80), rng.randint(10, 80), rng.randint(40, 120))
    if kind == "card":
        w = 640
        h = int(w / rng.choice([1.586, 1.586, 1.42, 1.65]))
        pale = style == "val" and rng.random() < 0.5 or rng.random() < 0.3
        base = paper_tint if pale else tuple(int(c) for c in np.clip(np.array(paper_tint) + np.array([rng.randint(-90, 40) for _ in range(3)]), 20, 250))
        im = Image.new("RGBA", (w, h), base + (255,))
        d = ImageDraw.Draw(im)
        band = tuple(int(c) for c in np.random.default_rng(rng.randint(0, 1 << 30)).uniform(30, 200, 3))
        if rng.random() < 0.7:
            d.rectangle([0, 0, w, int(h * rng.uniform(0.14, 0.25))], fill=band)
        # guilloche-like background lines
        for _ in range(rng.randint(0, 14)):
            y = rng.randint(0, h)
            d.line([0, y, w, y + rng.randint(-60, 60)], fill=tuple(min(255, c + 12) for c in base), width=rng.randint(1, 3))
        px = int(w * rng.uniform(0.04, 0.08))
        ph, pw = int(h * 0.5), int(w * 0.26)
        py = int(h * rng.uniform(0.3, 0.4))
        if rng.random() < 0.9:
            sx = px if rng.random() < 0.7 else w - px - pw
            d.rectangle([sx, py, sx + pw, py + ph], fill=tuple(int(c) for c in np.clip(np.array(band) * rng.uniform(0.5, 1.3), 0, 255)))
            d.ellipse([sx + pw * 0.25, py + ph * 0.12, sx + pw * 0.75, py + ph * 0.55], fill=(210, 180, 160))
            tx = px + pw + int(w * 0.04) if sx == px else px
        else:
            tx = px
        y = int(h * rng.uniform(0.28, 0.34))
        for _ in range(rng.randint(3, 6)):
            y += _text(d, (tx, y), _line(rng, rng.randint(1, 3)).upper() if rng.random() < 0.5 else _digits(rng, 9), int(h * 0.075), ink, fonts, rng, int(w * 0.58))
        r = rng.choice([0, 14, 28, 40])
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], r, fill=255)
        im.putalpha(mask)
        p["pale"] = pale
        return im, p
    if kind == "receipt":
        w = rng.randint(300, 400)
        h = int(w * rng.uniform(2.2, 5.0))
        base = tuple(int(c) for c in np.clip(np.array(paper_tint) + rng.randint(-8, 8), 150, 255))
        im = Image.new("RGBA", (w, h), base + (255,))
        d = ImageDraw.Draw(im)
        size = int(w * 0.055)
        y = int(h * 0.02)
        while y < h * 0.95:
            if rng.random() < 0.12:
                y += size // 2
                continue
            y += _text(d, (int(w * 0.06), y), (_line(rng, 3) + " " + f"{rng.uniform(0, 99):.2f}"), size, ink, fonts, rng, int(w * 0.88))
        mask = Image.new("L", (w, h), 255)
        if rng.random() < 0.6:  # torn / zigzag end
            md = ImageDraw.Draw(mask)
            for x in range(0, w, 12):
                md.polygon([(x, h), (x + 6, h - 8), (x + 12, h)], fill=0)
        im.putalpha(mask)
        return im, p
    # letter and invoice
    w = 560
    h = int(w * rng.choice([1.414, 1.294, 1.414]))
    base = tuple(int(c) for c in np.clip(np.array(paper_tint) + rng.randint(-6, 6), 160, 255))
    im = Image.new("RGBA", (w, h), base + (255,))
    d = ImageDraw.Draw(im)
    m = int(w * 0.09)
    y = m
    if kind == "invoice" or rng.random() < 0.4:
        d.rectangle([m, y, m + int(w * rng.uniform(0.15, 0.3)), y + int(h * 0.05)], fill=tuple(int(c) for c in np.random.default_rng(rng.randint(0, 1 << 30)).uniform(30, 190, 3)))
    y += int(h * 0.07)
    y += _text(d, (m, y), _line(rng, 2).upper(), int(w * 0.05), ink, fonts, rng, w - 2 * m)
    y += int(h * 0.02)
    size = int(w * 0.03)
    if kind == "invoice":
        for _ in range(rng.randint(2, 4)):
            y += _text(d, (m, y), _line(rng, 4), size, ink, fonts, rng, w - 2 * m)
        y += size
        cols = rng.randint(3, 5)
        top = y
        rows = rng.randint(5, 12)
        rh = int(size * 1.9)
        for r in range(rows):
            for c in range(cols):
                x = m + (w - 2 * m) * c // cols
                _text(d, (x + 4, top + r * rh + 3), _digits(rng, rng.randint(2, 7)) if c else _line(rng, 2), size, ink, fonts, rng, (w - 2 * m) // cols - 6)
            d.line([m, top + (r + 1) * rh, w - m, top + (r + 1) * rh], fill=(150, 150, 150), width=1)
        d.rectangle([m, top, w - m, top + rows * rh], outline=(120, 120, 120), width=2)
    else:
        while y < h - m * 1.5:
            if rng.random() < 0.15:
                y += size
                continue
            y += _text(d, (m, y), _line(rng, rng.randint(5, 11)), size, ink, fonts, rng, w - 2 * m)
    return im, p


# ------------------------------------------------------------------------------------------------------------------ scene
# Real backgrounds and the hard mix are switched on by environment variables so worker processes inherit them: OUTLINE_BG_DIR is a prepared
# set (images.npy + meta.jsonl, as written by this module) of pictures with no document in them, used as scene backgrounds; OUTLINE_HARD=1
# turns on the harder mix (more pale-on-pale, receipts, hidden edges, curled paper).
_REAL_BG: list | None = None


def real_backgrounds() -> list:
    global _REAL_BG
    if _REAL_BG is None:
        d = os.environ.get("OUTLINE_BG_DIR")
        _REAL_BG = []
        if d:
            imgs = np.load(Path(d) / "images.npy", mmap_mode="r")
            for i, line in enumerate(open(Path(d) / "meta.jsonl")):
                w, h = json.loads(line)["size"]
                _REAL_BG.append(np.array(imgs[i][:h, :w]))
    return _REAL_BG


def real_background(W: int, H: int, nrng: np.random.Generator, rng: random.Random) -> np.ndarray:
    """A random crop of a real picture, mirrored and turned by quarter turns, resampled to W x H."""
    src = rng.choice(real_backgrounds())
    sh, sw = src.shape[:2]
    k = rng.choice([1.0, 1.0, 0.7, 0.5])
    cw, ch = max(16, int(sw * k)), max(16, int(sh * k))
    x0, y0 = rng.randint(0, sw - cw), rng.randint(0, sh - ch)
    crop = src[y0 : y0 + ch, x0 : x0 + cw]
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    if rng.random() < 0.5:
        crop = np.rot90(crop, rng.choice([1, 2, 3]))
    return np.asarray(Image.fromarray(np.ascontiguousarray(crop)).resize((W, H), Image.BICUBIC), dtype=np.float32)


def curl(arr: np.ndarray, alpha: np.ndarray, corners_px: np.ndarray, nrng: np.random.Generator, strength: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bend and crumple a placed document: a smooth random displacement field moves the pixels, the alpha and the corners together."""
    from scipy.ndimage import map_coordinates

    H, W = alpha.shape
    dx, dy = (sum(gaussian_filter(nrng.standard_normal((H, W)), sg) * (sg * strength * wt) for sg, wt in ((24.0, 1.0), (9.0, 0.3))) for _ in range(2))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    coords = [yy + dy, xx + dx]
    out = np.stack([map_coordinates(arr[..., c], coords, order=1, mode="nearest") for c in range(3)], -1)
    al = map_coordinates(alpha, coords, order=1, mode="constant")
    moved = corners_px.copy()
    for i, (x, y) in enumerate(corners_px):  # a pixel at output p came from p + d(p), so a source point q appears near q - d(q)
        xi, yi = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
        moved[i] = (x - dx[yi, xi], y - dy[yi, xi])
    return out, al, moved


def _skin(rng: random.Random) -> np.ndarray:
    return np.array(rng.choice([(236, 188, 160), (198, 134, 100), (141, 85, 56), (255, 219, 172), (92, 56, 38)])) * rng.uniform(0.85, 1.1)


def _poly_mask(W: int, H: int, pts, blur: float = 0.7) -> np.ndarray:
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon([tuple(p) for p in pts], fill=255)
    return gaussian_filter(np.asarray(m, dtype=np.float32) / 255.0, blur)


def _finger(W: int, H: int, rng: random.Random, target: np.ndarray, away: float) -> tuple[np.ndarray, np.ndarray]:
    """A finger or thumb reaching from outside toward `target`: returns (mask, colour image)."""
    ang = rng.uniform(0, 2 * math.pi)
    d = np.array([math.cos(ang), math.sin(ang)])
    n = np.array([-d[1], d[0]])
    wd = rng.uniform(0.045, 0.09) * min(W, H)
    length = away * rng.uniform(0.5, 1.0)
    base = target + d * length
    tip = target + d * rng.uniform(-0.02, 0.04) * min(W, H)
    pts = []
    for t in np.linspace(0, 1, 9):
        c = tip + (base - tip) * t
        r = wd * (0.5 + 0.55 * min(1, t * 3))
        pts.append(c + n * r)
    for t in np.linspace(1, 0, 9):
        c = tip + (base - tip) * t
        r = wd * (0.5 + 0.55 * min(1, t * 3))
        pts.append(c - n * r)
    m = _poly_mask(W, H, pts, 1.2)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    shade = 1 + 0.18 * (((xx - tip[0]) * n[0] + (yy - tip[1]) * n[1]) / (wd * 0.8))
    col = _skin(rng)[None, None, :] * shade[..., None]
    return m, col


def _quad_from_rect(w: int, h: int, hm: np.ndarray) -> np.ndarray:
    return sp.apply_h(hm, np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64))


def museum_backdrop(W: int, H: int, nrng: np.random.Generator, rng: random.Random) -> np.ndarray:
    """A plain photographic backdrop: black, grey, white, cloth in blue, green or beige, with a slow lighting gradient, fabric grain and sometimes a scale strip or colour patches
    along one edge (copy-stand habit)."""
    base = np.array(rng.choice([(12, 12, 14), (40, 40, 44), (96, 96, 100), (150, 150, 152), (235, 235, 235), (30, 50, 90), (40, 80, 60), (190, 176, 150), (70, 60, 52), (120, 20, 30)]), np.float32)
    base = np.clip(base * rng.uniform(0.85, 1.15) + nrng.uniform(-6, 6, 3), 0, 255)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    grad = ((xx / W - 0.5) * math.cos(ang) + (yy / H - 0.5) * math.sin(ang)) * rng.uniform(-0.25, 0.25)
    vig = -rng.uniform(0, 0.3) * (((xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2) * 2)
    grain = gaussian_filter(nrng.standard_normal((H, W, 1)).astype(np.float32), rng.uniform(0.4, 1.2)) * rng.uniform(0.5, 5.0)
    img = base[None, None, :] * (1 + grad + vig)[..., None] + grain
    if rng.random() < 0.3:  # a ruler or colour-patch strip along an edge
        t = max(3, int(rng.uniform(0.03, 0.06) * min(W, H)))
        patches = np.array([[rng.randint(0, 255)] * 3 if rng.random() < 0.5 else [rng.randint(0, 255) for _ in range(3)] for _ in range(12)], np.float32)
        strip = np.repeat(patches[np.minimum((np.arange(W) * 12 // W), 11)][None], t, 0) if rng.random() < 0.5 else np.full((t, W, 3), rng.choice([20, 235]), np.float32)
        if rng.random() < 0.5:
            img[:t] = strip
        else:
            img[H - t :] = strip
    return np.clip(img, 1, 254)


def age_paper(warped: np.ndarray, alpha: np.ndarray, W: int, H: int, nrng: np.random.Generator, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    low = gaussian_filter(nrng.standard_normal((H, W, 1)).astype(np.float32), rng.uniform(6, 20))
    low = low / (np.abs(low).max() + 1e-6)
    warped = warped * (1 + low * rng.uniform(0.02, 0.12))  # stains and uneven yellowing
    spots = (gaussian_filter(nrng.random((H, W, 1)).astype(np.float32), 1.0) > rng.uniform(0.93, 0.995)).astype(np.float32)
    warped = warped * (1 - gaussian_filter(spots, 1.2) * rng.uniform(0.2, 0.6))  # foxing
    edge = 1 - gaussian_filter(alpha, rng.uniform(3, 8))
    warped = warped * (1 - np.clip(edge, 0, 1)[..., None] * rng.uniform(0.0, 0.25))  # darkened edges
    if rng.random() < 0.4:  # deckle: wobble the edge
        n = gaussian_filter(nrng.standard_normal((H, W)).astype(np.float32), 1.5)
        alpha = np.clip((gaussian_filter(alpha, 1.0) - 0.5 + n * rng.uniform(0.05, 0.25)) * 4 + 0.5, 0, 1)
    return warped, alpha


def make_scene(seed: int, idx: int, split: str = "train", force: str | None = None, sleeve: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = random.Random(seed * 1_000_003 + idx)
    nrng = np.random.default_rng(seed * 1_000_003 + idx + 7)
    fonts = font_files(split)
    ar = rng.choice(ASPECTS)
    s = LONG_SIDE / max(ar)
    W, H = int(ar[0] * s), int(ar[1] * s)
    from gen.seg7_scene import procedural_background

    hard = os.environ.get("OUTLINE_HARD") == "1"
    museum = os.environ.get("OUTLINE_MUSEUM") == "1"  # archive and museum photography: an aged sheet or card on a plain backdrop, shot flat, some of it near the backdrop's tone
    pale_mode = os.environ.get("OUTLINE_PALE") == "1"  # pale paper on pale real surfaces: soft edges, faint shadows, folds, paper texture
    if museum:
        bg, meta_bg = museum_backdrop(W, H, nrng, rng), "museum"
    elif real_backgrounds() and rng.random() < (0.92 if pale_mode else 0.7):
        bg = real_background(W, H, nrng, rng)
        meta_bg = "real"
    else:
        bg = procedural_background(W, H, nrng, rng)
        meta_bg = "procedural"
    if pale_mode:  # lift the surface towards white and drain its colour, as a white table or sheet looks under room light
        g = bg.mean(2, keepdims=True)
        bg = np.clip(g + (bg - g) * rng.uniform(0.1, 0.5), 1, 255)
        gamma = math.log(rng.uniform(170, 238) / 255.0) / math.log(max(float(bg.mean()), 2.0) / 255.0)
        bg = 255.0 * (bg / 255.0) ** gamma
    elif meta_bg == "procedural" and rng.random() < 0.7:  # most tables, desks and cloths are not saturated
        grey = bg.mean(2, keepdims=True)
        bg = grey + (bg - grey) * rng.uniform(0.0, 0.45)
    kind = force or rng.choices(["doc", "empty", "fullframe", "distractor", "lookalike"], [0.88, 0.07, 0.0, 0.05, 0.0] if museum else [0.94, 0.02, 0.0, 0.0, 0.04] if pale_mode else [0.66, 0.06, 0.06, 0.08, 0.14])[0]
    doc_kind = rng.choices(KINDS, [0.08, 0.12, 0.50, 0.30] if museum else [0.03, 0.27, 0.40, 0.30] if pale_mode else [0.15, 0.40, 0.25, 0.20] if hard else [0.26, 0.30, 0.24, 0.20])[0]
    if sleeve:
        kind, doc_kind = "doc", "card"
    if kind == "lookalike":
        doc_kind = rng.choice(["keyboard", "keyboard", "screen", "book"])
    meta: dict = {"scene": kind, "doc_kind": doc_kind if kind != "empty" else None, "size": [W, H], "split": split, "bg": meta_bg}
    paper = tuple(int(c) for c in np.clip(nrng.uniform(225, 255, 3) * np.array([1, 1, rng.uniform(0.9, 1)]), 0, 255))
    if pale_mode:  # the paper is nearly the surface's own colour, a few levels lighter or darker
        paper = tuple(int(c) for c in np.clip(bg.reshape(-1, 3).mean(0) * rng.uniform(0.97, 1.1) + nrng.uniform(-3, 6, 3), 195, 255))
    if museum:  # paper that has aged: cream, tan or grey, rarely bright white
        paper = tuple(int(c) for c in np.clip(np.array(rng.choice([(236, 226, 200), (222, 205, 168), (205, 190, 160), (240, 236, 224), (214, 210, 200), (196, 176, 140), (248, 246, 240)])) + nrng.uniform(-8, 8, 3), 120, 255))
    corners = np.zeros((4, 2), dtype=np.float32)
    presence = 0.0
    img = bg.copy()

    def place_rect(col, frac):  # a distractor: a plain rectangle (book, phone, tile) with edges like a document's
        cw, ch = frac * W, frac * H * rng.uniform(0.6, 1.4)
        src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]])
        dst = src + nrng.uniform(-0.1, 0.1, (4, 2)) * np.array([cw, ch])
        a = rng.uniform(0, 2 * math.pi)
        r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        dst = (dst - dst.mean(0)) @ r.T + np.array([rng.uniform(0.15, 0.85) * W, rng.uniform(0.15, 0.85) * H])
        hm = sp.homography(src, dst)
        m = np.asarray(sp.warp(np.full((int(ch) + 1, int(cw) + 1, 3), 255, np.float32), hm, (W, H), np.zeros(3, np.float32))[..., 0] / 255.0)
        return m, np.array(col, np.float32)

    if kind == "fullframe":
        im, _ = flat_document(doc_kind, rng, fonts, paper, split)
        rgba = np.asarray(im.resize((W, H), Image.LANCZOS), dtype=np.float32)
        a = rgba[..., 3:4] / 255.0
        img = rgba[..., :3] * a + bg * (1 - a)
        meta["frame_fill"] = True
    elif kind in ("doc", "distractor", "lookalike"):
        if kind == "distractor" or rng.random() < (0.04 if museum else 0.2):
            for _ in range(rng.randint(1, 3)):
                m, col = place_rect(nrng.uniform(30, 235, 3), rng.uniform(0.2, 0.55))
                img = img * (1 - m[..., None]) + col[None, None, :] * m[..., None]
                if rng.random() < 0.5:  # a text-like inner pattern so it looks like a card or a book
                    yy, xx = np.mgrid[0:H, 0:W]
                    stripes = ((yy // 7) % 2 == 0).astype(np.float32) * 0.15
                    img = img * (1 - (m * stripes)[..., None])
        if kind in ("doc", "lookalike"):
            im, dp = flat_document(doc_kind, rng, fonts, paper, split)
            meta.update(dp)
            dw, dh = im.size
            frac = math.sqrt(rng.uniform(0.04, 0.8) if rng.random() < 0.8 else rng.uniform(0.02, 0.1))
            if museum:
                frac = math.sqrt(rng.uniform(0.08, 0.75))
            scale = frac * math.sqrt(W * H) / math.sqrt(dw * dh) * (1.0 if doc_kind != "receipt" else 1.35)
            strength = rng.choice([0.02, 0.06, 0.12, 0.2, 0.3]) if rng.random() < 0.8 else rng.uniform(0.3, 0.42)
            if museum:  # copy-stand photography: nearly fronto-parallel
                strength = rng.choice([0.0, 0.01, 0.02, 0.04, 0.08])
            src = np.array([[0, 0], [dw, 0], [dw, dh], [0, dh]], dtype=np.float64)
            dst = src * scale
            dst = dst + nrng.uniform(-strength, strength, (4, 2)) * np.array([dw, dh]) * scale
            a = math.radians(rng.uniform(-25, 25) if rng.random() < 0.65 else rng.uniform(-180, 180))
            r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            ctr = np.array([rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H])
            leaves = rng.random() < (0.3 if hard else 0.15)  # a document cropped by the frame; otherwise it lies fully inside, with a small margin
            if leaves:
                ctr = np.array([rng.choice([rng.uniform(-0.05, 0.1), rng.uniform(0.9, 1.05)]) * W, rng.uniform(0.2, 0.8) * H]) if rng.random() < 0.5 else \
                    np.array([rng.uniform(0.2, 0.8) * W, rng.choice([rng.uniform(-0.05, 0.1), rng.uniform(0.9, 1.05)]) * H])
            dst = (dst - dst.mean(0)) @ r.T + ctr
            if not leaves:
                lo, hi = dst.min(0), dst.max(0)
                fit = min(1.0, 0.96 * W / max(hi[0] - lo[0], 1), 0.96 * H / max(hi[1] - lo[1], 1))
                dst = (dst - dst.mean(0)) * fit + dst.mean(0)
                lo, hi = dst.min(0), dst.max(0)
                dst = dst + np.array([max(0.02 * W - lo[0], 0) + min(0.98 * W - hi[0], 0), max(0.02 * H - lo[1], 0) + min(0.98 * H - hi[1], 0)])
            meta["leaves"] = leaves
            hm = sp.homography(src, dst)
            arr = np.asarray(im, dtype=np.float32)
            warped = sp.warp(arr[..., :3], hm, (W, H), np.zeros(3, np.float32))
            alpha = np.clip(sp.warp(np.repeat(arr[..., 3:4], 3, 2), hm, (W, H), np.zeros(3, np.float32))[..., 0] / 255.0, 0, 1)
            corners = _quad_from_rect(dw, dh, hm).astype(np.float32)
            if (hard and doc_kind in ("receipt", "letter", "invoice") and rng.random() < 0.5) or rng.random() < 0.08:
                warped, alpha, moved = curl(warped, alpha, corners, nrng, rng.uniform(0.15, 0.5))
                corners = moved.astype(np.float32)
                meta["curled"] = True
            if museum:  # foxing, stains, darkened edges and a deckle edge: the surface of an old sheet, drawn before any camera effect
                warped, alpha = age_paper(warped, alpha, W, H, nrng, rng)
                if rng.random() < 0.4:
                    alpha = gaussian_filter(alpha, rng.uniform(0.4, 1.4))
                if rng.random() < 0.35:  # near the backdrop's tone
                    k = rng.uniform(0.6, 0.95)
                    img = img * (1 - k) + np.array(paper, np.float32)[None, None, :] * rng.uniform(0.8, 1.0) * k
                    meta["pale_bg"] = round(float(k), 2)
                meta["museum"] = True
            if pale_mode:
                alpha = gaussian_filter(alpha, rng.uniform(0.4, 1.6))  # a soft, low-contrast edge
                tex = gaussian_filter(nrng.standard_normal((H, W, 1)).astype(np.float32), 1.3) * rng.uniform(0.01, 0.03)  # paper grain
                warped = warped * (1 + tex)
                if doc_kind in ("letter", "invoice") and rng.random() < 0.5:  # a fold: one side of a crease a little darker, a thin shaded line along it
                    p0 = corners.mean(0) + nrng.uniform(-0.15, 0.15, 2) * np.array([W, H]) * 0.5
                    th = rng.uniform(0, math.pi)
                    nn = np.array([math.cos(th), math.sin(th)])
                    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
                    dist = (xx - p0[0]) * nn[0] + (yy - p0[1]) * nn[1]
                    warped = warped * (1 - 0.05 * rng.uniform(0.3, 1.0) * (dist > 0)[..., None] - 0.08 * np.exp(-(dist / 1.5) ** 2)[..., None])
                    meta["fold"] = True
                meta["pale_bg"] = 1.0
            # background close to the paper: pale on pale
            elif rng.random() < (0.65 if hard else 0.4):
                k = rng.uniform(0.8, 0.98) if hard else rng.uniform(0.65, 0.95)
                tint = np.array(paper, np.float32) * rng.uniform(0.85, 1.0)
                img = img * (1 - k) + tint[None, None, :] * k + gaussian_filter(nrng.standard_normal((H, W, 1)).astype(np.float32), 1.5) * 3
                meta["pale_bg"] = round(float(k), 2)
            # shadow
            if rng.random() < 0.7:
                off = nrng.uniform(-1, 1, 2) * rng.uniform(2, 18)
                sh = gaussian_filter(np.roll(np.roll(alpha, int(off[1]), 0), int(off[0]), 1), rng.uniform(2, 10))
                img = img * (1 - 0.5 * rng.uniform(0.2, 1.0) * sh[..., None])
            # plastic sleeve around a card: a slightly larger rounded edge with its own highlight
            if doc_kind == "card" and (sleeve or rng.random() < 0.35):
                big = np.array([[-0.03 * dw, -0.04 * dh], [1.03 * dw, -0.04 * dh], [1.03 * dw, 1.04 * dh], [-0.03 * dw, 1.04 * dh]])
                sq = sp.apply_h(hm, big)
                sm = _poly_mask(W, H, sq, 1.0)
                edge = np.clip(sm - gaussian_filter(sm, 2.0) * 1.0, 0, 1) + np.clip(gaussian_filter(sm, 2.0) - sm, 0, 1)
                img = img * (1 - 0.35 * sm[..., None]) + 0.35 * sm[..., None] * 235 * rng.uniform(0.9, 1.0)
                img = img * (1 - 0.6 * edge[..., None]) + 0.6 * edge[..., None] * rng.choice([245, 120])
                meta["sleeve"] = True
            img = img * (1 - alpha[..., None]) + warped * alpha[..., None]
            if meta.get("sleeve"):  # wrinkles and an edge reflection over the card, inside the sleeve
                wim = Image.new("L", (W, H), 0)
                wd = ImageDraw.Draw(wim)
                for _ in range(rng.randint(2, 9)):
                    c0 = sq.mean(0) + nrng.uniform(-0.3, 0.3, 2) * np.array([W, H]) * 0.4
                    pts = [(c0[0] + t * rng.uniform(-40, 40), c0[1] + t * rng.uniform(-40, 40) + rng.uniform(-6, 6)) for t in np.linspace(-1, 1, 6)]
                    wd.line(pts, fill=rng.randint(80, 255), width=rng.randint(1, 3))
                wr = gaussian_filter(np.asarray(wim, dtype=np.float32) / 255.0, 1.0) * sm
                img = img + (wr * rng.choice([-1, 1]) * rng.uniform(30, 90))[..., None]
                img = img + (np.clip(sm - gaussian_filter(sm, 6.0), 0, 1) * rng.uniform(60, 160))[..., None] * (rng.random() < 0.7)
            frac_vis = float(alpha.mean())
            area = 0.5 * abs(np.dot(corners[:, 0], np.roll(corners[:, 1], -1)) - np.dot(corners[:, 1], np.roll(corners[:, 0], -1))) / (W * H)
            meta["visible"] = round(frac_vis, 4)
            meta["area"] = round(float(area), 4)
            presence = 1.0 if 0.02 <= frac_vis and area < 0.9 and kind == "doc" else 0.0
            # sleeve glare streak over the document
            if meta.get("sleeve") or rng.random() < 0.2:
                yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
                g = np.exp(-(((xx - rng.uniform(0, W)) * math.cos(a) + (yy - rng.uniform(0, H)) * math.sin(a)) / rng.uniform(10, 40)) ** 2)
                img = img + (g * alpha * rng.uniform(40, 130))[..., None]
            # occluders: fingers and objects over edges and corners, truth stays at the real corners
            if rng.random() < (0.05 if museum else 0.22 if pale_mode else 0.55 if hard else 0.3):
                for _ in range(rng.randint(1, 3)):
                    c = corners[rng.randrange(4)] if rng.random() < 0.6 else (corners[rng.randrange(4)] + corners[rng.randrange(4)]) / 2
                    c = np.clip(c, 0, [W, H])
                    m, col = _finger(W, H, rng, c, 0.4 * min(W, H))
                    img = img * (1 - m[..., None]) + col * m[..., None]
                meta["hand"] = True
            if rng.random() < (0.1 if pale_mode else 0.35 if hard else 0.15):  # an object over a corner or along an edge: a pen, coin, phone or cup
                c = corners[rng.randrange(4)] if rng.random() < 0.6 else (corners[rng.randrange(4)] + corners[rng.randrange(4)]) / 2
                rad = rng.uniform(0.03, 0.09) * min(W, H)
                yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
                m = np.clip(rad - np.hypot(xx - c[0], yy - c[1]), 0, 1)
                img = img * (1 - m[..., None]) + nrng.uniform(20, 230, 3)[None, None, :] * m[..., None]
                meta["object"] = True
    # camera chain at scene size
    sev = rng.choices(["clean", "light", "photo", "heavy"], [0.4, 0.4, 0.15, 0.05] if museum else [0.1, 0.3, 0.4, 0.2])[0]
    img, ph = sp.photo(np.clip(img, 0, 255).astype(np.float32), nrng, sev, extent=0.8)
    meta["photo"] = ph
    out = np.full((SIZE, SIZE, 3), 128, dtype=np.uint8)  # the scene sits top-left in a neutral square; meta.size holds its real width and height
    out[:H, :W] = np.clip(img, 0, 255).astype(np.uint8)
    corners = corners / np.array([W, H], dtype=np.float32)
    meta["presence"] = presence
    if kind == "lookalike":
        meta["lookalike"] = doc_kind
    return out, corners, meta


def _work(args):
    seed, a, b, split, sleeve = args
    out = []
    for i in range(a, b):
        out.append(make_scene(seed, i, split, sleeve=sleeve))
    return out


def cmd_make(a) -> None:
    if a.hard:
        os.environ["OUTLINE_HARD"] = "1"
    if a.bg_dir:
        os.environ["OUTLINE_BG_DIR"] = a.bg_dir
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seed = a.seed + (0 if a.split == "train" else 7_000_000)  # disjoint seed ranges per split
    chunks = [(seed, i, min(a.n, i + 200), a.split, a.sleeve) for i in range(0, a.n, 200)]
    imgs = np.lib.format.open_memmap(out / "images.npy", mode="w+", dtype=np.uint8, shape=(a.n, SIZE, SIZE, 3))
    cors = np.zeros((a.n, 4, 2), dtype=np.float32)
    k = 0
    with ProcessPoolExecutor(a.workers) as ex, open(out / "meta.jsonl", "w") as mf:
        for res in ex.map(_work, chunks):
            for im, c, m in res:
                imgs[k] = im
                cors[k] = c
                mf.write(json.dumps(m) + "\n")
                k += 1
    imgs.flush()
    np.save(out / "corners.npy", cors)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    (out / "manifest.json").write_text(json.dumps({"generator": "gen.outline_scene", "seed": seed, "split": a.split, "n": a.n, "size": SIZE, "sleeve_slice": a.sleeve, "git_commit": commit,
                                                    "fonts": len(font_files(a.split)), "sources": "synthetic: procedural backgrounds, rendered documents, open fonts (see data/fonts.yaml)"}, indent=1))
    print("wrote", a.n, "pictures to", out)


def cmd_sheet(a) -> None:
    d = Path(a.data)
    imgs = np.load(d / "images.npy", mmap_mode="r")
    cors = np.load(d / "corners.npy")
    metas = [json.loads(line) for line in open(d / "meta.jsonl")]
    n = min(a.count, len(imgs))
    cols = 6
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * SIZE, rows * SIZE))
    for i in range(n):
        im = Image.fromarray(np.array(imgs[i]))
        W, H = metas[i]["size"]
        dr = ImageDraw.Draw(im)
        if metas[i]["presence"]:
            q = [(float(x) * W, float(y) * H) for x, y in cors[i]]
            dr.line(q + [q[0]], fill=(255, 0, 0), width=2)
            for j, (x, y) in enumerate(q):
                dr.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(0, 255, 0) if j == 0 else (255, 255, 0))
        else:
            dr.text((4, 4), metas[i]["scene"], fill=(0, 0, 255))
        sheet.paste(im, ((i % cols) * SIZE, (i // cols) * SIZE))
    sheet.save(a.out)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", required=True)
    m.add_argument("--n", type=int, required=True)
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("--split", choices=["train", "val"], default="train")
    m.add_argument("--workers", type=int, default=8)
    m.add_argument("--hard", action="store_true", help="harder mix: more receipts, pale-on-pale, curled paper, hidden edges")
    m.add_argument("--bg-dir", help="a prepared set of no-document pictures to use as real scene backgrounds")
    m.add_argument("--sleeve", action="store_true", help="every picture is a card in a plastic sleeve (the held-out sleeve slice)")
    s = sub.add_parser("sheet")
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--count", type=int, default=36)
    a = ap.parse_args()
    {"make": cmd_make, "sheet": cmd_sheet}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
