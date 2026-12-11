"""Photographic degradation of rendered displays: perspective, glare, reflections, backlight, moire, blur, noise, JPEG.

Every function takes float RGB [H, W, 3] (0..255) and a numpy Generator, returns the new image, and the geometry helpers return the
homography so truth quads move with the pixels. Nothing here depends on the display style: the same chain is applied to training
crops, dev panels and whole scenes, with parameters recorded per sample.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, gaussian_filter, map_coordinates


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 matrix mapping the four `src` points onto `dst` (both [4, 2])."""
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    p = np.linalg.solve(np.array(a, dtype=np.float64), np.array(b, dtype=np.float64))
    return np.append(p, 1.0).reshape(3, 3)


def apply_h(hm: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ hm.T
    return p[:, :2] / p[:, 2:3]


def warp(img: np.ndarray, hm: np.ndarray, size: tuple[int, int], fill: np.ndarray) -> np.ndarray:
    """Resamples `img` through homography `hm` (input -> output) into `size` = (W, H); outside pixels take `fill` (RGB)."""
    inv = np.linalg.inv(hm)
    coeffs = (inv / inv[2, 2]).ravel()[:8]
    out = np.empty((size[1], size[0], 3), dtype=np.float32)
    for c in range(3):
        im = Image.fromarray(np.clip(img[..., c] - fill[c], -255, 255).astype(np.float32) + 0.0, mode="F")
        out[..., c] = np.asarray(im.transform(size, Image.PERSPECTIVE, tuple(coeffs), Image.BICUBIC), dtype=np.float32) + fill[c]
    return out


def corner_jitter(w: int, h: int, rng: np.random.Generator, strength: float, rot_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Source rectangle corners and a jittered, slightly rotated destination quad. `strength` is the corner shift in fractions of the size."""
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    dst = src + rng.uniform(-strength, strength, (4, 2)) * np.array([w, h])
    if rot_deg:
        a = np.radians(rng.uniform(-rot_deg, rot_deg))
        c = np.array([w / 2, h / 2])
        r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        dst = (dst - c) @ r.T + c
    return src, dst


def backlight(img: np.ndarray, rng: np.random.Generator, p: dict) -> np.ndarray:
    H, W, _ = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / W - 0.5, yy / H - 0.5
    a = rng.uniform(0, 2 * np.pi)
    amp = rng.uniform(0.0, 0.45)
    field = 1 + amp * (u * np.cos(a) + v * np.sin(a)) * 2
    cx, cy = rng.uniform(-0.4, 0.4, 2)
    vign = rng.uniform(0.0, 0.5)
    field = field * (1 - vign * np.clip(((u - cx) ** 2 + (v - cy) ** 2) * 2.2, 0, 1))
    p["backlight"] = [round(float(amp), 3), round(float(vign), 3)]
    return img * np.clip(field, 0.2, 1.8)[..., None]


def glare(img: np.ndarray, rng: np.random.Generator, p: dict, strength: float) -> np.ndarray:
    H, W, _ = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out = img.copy()
    n = int(rng.integers(1, 3))
    for _ in range(n):
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        sx, sy = rng.uniform(0.08, 0.5) * W, rng.uniform(0.06, 0.4) * H
        a = rng.uniform(0, np.pi)
        dx, dy = xx - cx, yy - cy
        rx, ry = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        blob = np.exp(-0.5 * ((rx / sx) ** 2 + (ry / sy) ** 2))
        if rng.random() < 0.4:  # a streak: a long narrow band
            blob = np.exp(-0.5 * ((rx / (sx * 3)) ** 2 + (ry / (sy * 0.15)) ** 2))
        k = strength * rng.uniform(0.3, 1.0) * 255
        tint = np.array([1.0, rng.uniform(0.92, 1.0), rng.uniform(0.85, 1.0)], dtype=np.float32)
        out += blob[..., None] * k * tint
    p["glare"] = n
    return out


def reflection(img: np.ndarray, rng: np.random.Generator, p: dict) -> np.ndarray:
    """A soft-edged bright pane (a window or lamp seen in the cover glass) plus, sometimes, a faint flipped copy of the display."""
    H, W, _ = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out = img.copy()
    x0, x1 = sorted(rng.uniform(-0.2, 1.2, 2) * W)
    y0, y1 = sorted(rng.uniform(-0.2, 1.2, 2) * H)
    soft = rng.uniform(0.01, 0.12) * max(H, W)
    pane = (1 / (1 + np.exp(-(xx - x0) / soft))) * (1 / (1 + np.exp((xx - x1) / soft))) * (1 / (1 + np.exp(-(yy - y0) / soft))) * (1 / (1 + np.exp((yy - y1) / soft)))
    k = rng.uniform(0.08, 0.35) * 255
    out += pane[..., None] * k
    if rng.random() < 0.3:
        flip = np.flipud(img)
        shift = int(rng.uniform(0.02, 0.2) * H)
        out = out * 0.88 + np.roll(flip, shift, axis=0) * rng.uniform(0.05, 0.14)
    p["reflection"] = round(float(k), 1)
    return out


def moire(img: np.ndarray, rng: np.random.Generator, p: dict) -> np.ndarray:
    H, W, _ = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    th = rng.uniform(0, np.pi)
    period = rng.uniform(2.6, 9.0)
    amp = rng.uniform(0.03, 0.22)
    f = 1 + amp * np.sin(2 * np.pi * (xx * np.cos(th) + yy * np.sin(th)) / period + rng.uniform(0, 6.28))
    if rng.random() < 0.5:  # a second grating: the pixel grid of the screen beating against the sensor
        th2 = th + rng.uniform(0.2, 1.3)
        f = f * (1 + amp * 0.7 * np.sin(2 * np.pi * (xx * np.cos(th2) + yy * np.sin(th2)) / (period * rng.uniform(0.8, 1.3))))
    p["moire"] = [round(float(period), 2), round(float(amp), 3)]
    return img * f[..., None]


def blur(img: np.ndarray, rng: np.random.Generator, p: dict, sigma: float) -> np.ndarray:
    p["blur"] = round(float(sigma), 2)
    out = np.stack([gaussian_filter(img[..., c], sigma) for c in range(3)], -1)
    return out


def motion(img: np.ndarray, rng: np.random.Generator, p: dict, length: float) -> np.ndarray:
    n = int(max(3, round(length)) | 1)
    k = np.zeros((n, n), dtype=np.float32)
    a = rng.uniform(0, np.pi)
    c = n // 2
    for s in np.linspace(-c, c, 4 * n):
        k[int(round(c + s * np.sin(a))), int(round(c + s * np.cos(a)))] = 1
    k /= k.sum()
    p["motion"] = [n, round(float(a), 2)]
    return np.stack([convolve(img[..., c], k, mode="nearest") for c in range(3)], -1)


def noise(img: np.ndarray, rng: np.random.Generator, p: dict, read: float, shot: float) -> np.ndarray:
    p["noise"] = [round(float(read), 2), round(float(shot), 3)]
    lum = np.clip(img, 0, 255) / 255.0
    n = rng.standard_normal(img.shape).astype(np.float32)
    return img + n * (read + shot * 255 * np.sqrt(lum))


def jpeg(img: np.ndarray, q: int, p: dict) -> np.ndarray:
    p["jpeg"] = int(q)
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(q))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)


def color_cast(img: np.ndarray, rng: np.random.Generator, p: dict) -> np.ndarray:
    g = rng.uniform(0.85, 1.15, 3).astype(np.float32)
    p["cast"] = [round(float(x), 2) for x in g]
    return img * g


def resample(img: np.ndarray, scale: float, p: dict) -> np.ndarray:
    """Down and back up: the display photographed from far away and enlarged."""
    H, W, _ = img.shape
    p["resample"] = round(float(scale), 2)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    small = im.resize((max(8, int(W * scale)), max(8, int(H * scale))), Image.BILINEAR)
    return np.asarray(small.resize((W, H), Image.BICUBIC), dtype=np.float32)


def photo(img: np.ndarray, rng: np.random.Generator, severity: str = "photo", extent: float = 1.0) -> tuple[np.ndarray, dict]:
    """The camera chain on one image (no geometry). severity: clean | light | photo | heavy. `extent` scales blur with the digit size."""
    p: dict = {"severity": severity}
    if severity == "clean":
        if rng.random() < 0.3:
            img = jpeg(noise(img, rng, p, rng.uniform(0, 1.5), 0.0), int(rng.integers(75, 96)), p)
        return np.clip(img, 0, 255), p
    heavy = severity == "heavy"
    img = backlight(img, rng, p) if rng.random() < (0.8 if heavy else 0.6) else img
    if rng.random() < (0.55 if heavy else 0.4):
        img = glare(img, rng, p, rng.uniform(0.3, 1.0) if heavy else rng.uniform(0.15, 0.6))
    if rng.random() < 0.3:
        img = reflection(img, rng, p)
    if rng.random() < (0.35 if heavy else 0.25):
        img = moire(img, rng, p)
    if rng.random() < 0.7:
        img = color_cast(img, rng, p)
    if rng.random() < 0.35:
        img = resample(img, rng.uniform(0.35, 0.8), p)
    s = rng.uniform(0.3, 2.4 if heavy else 1.5) * extent
    if s > 0.35:
        img = blur(img, rng, p, s)
    if rng.random() < (0.2 if heavy else 0.1):
        img = motion(img, rng, p, rng.uniform(2, 8) * extent)
    img = noise(img, rng, p, rng.uniform(0.5, 7.0 if heavy else 4.0), rng.uniform(0.0, 0.05))
    img = jpeg(img, int(rng.integers(35 if heavy else 50, 95)), p)
    return np.clip(img, 0, 255), p
