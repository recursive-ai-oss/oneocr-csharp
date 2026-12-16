"""Seven-segment display data: exact-truth line packs for training, and panels (photo-like scenes) for the dev and sealed sets.

    uv run python -m gen.seg7 lines  --split train --n 300000 --seed 20268001 --out DIR --name seg7_train [--jobs 24] [--shard 30000]
    uv run python -m gen.seg7 panels --split dev --seed 20268101 --out DIR --counts lcd-clean=30,led-clean=30,lcd-photo=30,led-photo=30
    uv run python -m gen.seg7 sheet  --split train --n 48 --out FILE.png          # contact sheet of line crops, for looking at

Truth is exact: a display is drawn from the text it shows (gen/seg7_render.py), so the label is the text and the line box is the cell box
of the lit text. Label provenance: generator and seed only (no fonts, no model, no dataset).

Line packs use the layout `train.family` reads (`clean.u8` rows of 48 px high 8-bit crops plus `labels.jsonl`). The crop rule follows what the
reading stage cuts from a detected line: the ink box plus a margin of a fraction of the digit height, scaled to 48 px.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gen import seg7_photo as ph
from gen.seg7_render import (DEV_WORDS_7, SEG7, SEG14, TRAIN_WORDS_7, WORDS_14, Style, apply_dp_style, apply_ep_style, compose, draw_display, draw_display_font, sample_style)

OUT_H = 48
HEX = "0123456789AbCdEF"
SEALED_WORDS_7 = ["dEC", "ArEA", "LEAn", "bUSY", "rESEt", "FULL", "LEvEL", "PLAn", "dUEt", "Entr", "Cell", "Grid"]
DEV_WORDS_14 = ["GAIN", "LEVEL", "INPUT", "STANDBY", "SOURCE", "BASS"]
SEALED_WORDS_14 = ["TREBLE", "BALANCE", "SLEEP TIMER", "PRESET", "BAND", "SCAN"]
PREFIX_7 = "AbCcdEFHhLnoPrtUy"
SPLIT_SEEDS = {"train": 1, "dev": 2, "sealed": 3}


def rngs(seed: int, idx: int, split: str) -> tuple[random.Random, np.random.Generator]:
    h = int.from_bytes(hashlib.sha256(f"seg7/{split}/{seed}/{idx}".encode()).digest()[:8], "little")
    return random.Random(h), np.random.default_rng(h)


def draw(text: str, st: Style, rng: random.Random, **kw) -> dict:
    return draw_display_font(text, st, rng, **kw) if st.dsegfont else draw_display(text, st, rng, **kw)


# ---------------------------------------------------------------------------------------------------- texts
def _digits(rng, n):
    return "".join(rng.choice("0123456789") for _ in range(n))


def number(rng: random.Random, st: Style) -> str:
    n = rng.choice([1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 6])
    s = _digits(rng, n)
    if n > 1 and rng.random() < 0.92:
        s = str(rng.randint(1, 9)) + s[1:]
    if st.dp_slot and rng.random() < 0.55:
        s += "." + _digits(rng, rng.choice([1, 1, 2, 2, 3]))
    elif st.dp_slot and rng.random() < 0.04:
        s = "." + _digits(rng, rng.choice([1, 2]))
    elif st.dp_slot and rng.random() < 0.03:
        s += "."
    if rng.random() < 0.12:
        s = "-" + s
    return s


def dp_text(rng: random.Random, st: Style, no_point: bool = False) -> str:
    """A reading for the decimal-point lines: mostly numbers with a point, some without one (the glass still shows an unlit point there)."""
    if no_point or rng.random() < 0.22:  # no point lit
        t = _digits(rng, rng.choice([2, 3, 3, 4, 5]))
        if rng.random() < 0.9:
            t = str(rng.randint(1, 9)) + t[1:]
    else:
        a = _digits(rng, rng.choice([1, 1, 2, 2, 3, 4]))
        if len(a) > 1 and rng.random() < 0.9:
            a = str(rng.randint(1, 9)) + a[1:]
        t = a + "." + _digits(rng, rng.choice([1, 1, 2, 2, 3]))
        if rng.random() < 0.08:
            t = "." + t.split(".")[1]
    if rng.random() < 0.15:
        t = "-" + t
    r = rng.random()
    if r < 0.12:
        t += "°" + rng.choice(["C", "C", "F", ""])
    elif r < 0.2 and st.kind == "7":
        t += " " + rng.choice(["A", "V", "H", "L", "P", "C", "F", "t", "U", "o", "d", "n"])
    elif r < 0.26:
        t = t + " " + _digits(rng, rng.choice([1, 2])) + "." + _digits(rng, 1)
    if st.colon and rng.random() < 0.05:
        t = f"{rng.randint(0, 23)}:{rng.randint(0, 59):02d}"
    return t


def ep_text(rng: random.Random, st: Style) -> tuple[str, str]:
    """A reading of the kinds big readouts show, and its kind: a date with a point between digit pairs (12.12), a time with a colon (15:01), a decimal
    with a baseline point (21.3, 0.1), a whole number heavy in ones (101), a dash date (6-11). Ones are common on purpose: a seven-segment 1 lights
    only the right half of its cell, which leaves a long empty stretch in front of it."""

    def dd(a, b):
        return f"{rng.randint(a, b):02d}"

    def ds(n):
        return "".join(rng.choice("1111234567890") for _ in range(n))

    r = rng.random()
    if r < 0.16:
        t, kind = (dd(1, 31) if rng.random() < 0.85 else str(rng.randint(1, 9))) + "." + dd(1, 12), "date"
    elif r < 0.42 and st.colon:
        t, kind = dd(0, 23) + ":" + dd(0, 59) + (":" + dd(0, 59) if rng.random() < 0.3 else ""), "time"
    elif r < 0.66:
        a, b = ds(rng.choice([1, 1, 2, 3])), ds(rng.choice([1, 1, 2]))
        if rng.random() < 0.4:
            a = "0" if rng.random() < 0.5 else a
        if rng.random() < 0.5:
            b = b[:-1] + "1"
        t, kind = a + "." + b, "dec"
    elif r < 0.74:
        t, kind = ds(rng.randint(2, 5)), "int"
        if t[0] == "0" and len(t) > 2:
            t = "1" + t[1:]
    elif r < 0.94:
        t, kind = rng.choice([f"{dd(1, 31)}-{rng.randint(1, 9)}", f"{dd(1, 31)}-{rng.randint(1, 9)}", f"{rng.randint(1, 9)}-{dd(1, 31)}", f"{rng.randint(1, 31)}-{rng.randint(1, 12)}", f"{dd(1, 12)}-{dd(1, 31)}"]), "dash"
    else:
        t, kind = "0." + ds(rng.choice([1, 2])), "dec"
    if rng.random() < 0.08:
        t = "-" + t
    return t, kind


def sample_text(rng: random.Random, st: Style, split: str = "train") -> str:
    k = st.kind
    segs = SEG7 if k == "7" else SEG14
    for _ in range(20):
        r = rng.random()
        if r < 0.34:
            t = number(rng, st)
        elif r < 0.42 and st.colon:
            t = rng.choice([f"{rng.randint(0, 23)}:{rng.randint(0, 59):02d}", f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}",
                            f"{rng.randint(0, 23)}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}", f"{rng.randint(0, 9)}:{rng.randint(0, 59):02d}"])  # fmt: skip
        elif r < 0.46:
            t = rng.choice([f"{rng.randint(1, 12):02d}-{rng.randint(1, 31):02d}", f"{rng.randint(20, 29)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                            f"{rng.randint(1, 31)}-{rng.randint(1, 12)}"])  # fmt: skip
        elif r < 0.55:
            t = number(rng, st).replace(".", "") if rng.random() < 0.3 else number(rng, st)
            t += "°" + rng.choice(["", "C", "C", "F"])
        elif r < 0.60:
            t = "".join(rng.choice(HEX) for _ in range(rng.randint(2, 6)))
        elif r < 0.72:
            if k == "7":
                words = {"train": TRAIN_WORDS_7, "dev": DEV_WORDS_7, "sealed": SEALED_WORDS_7}[split]
            else:
                words = {"train": WORDS_14, "dev": DEV_WORDS_14, "sealed": SEALED_WORDS_14}[split]
            t = rng.choice(words)
        elif r < 0.80:
            if k == "7":
                t = rng.choice(PREFIX_7) + rng.choice(["", " ", ""]) + number(rng, st)
            else:
                t = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(rng.randint(1, 2))) + rng.choice(["", " "]) + number(rng, st)
        elif r < 0.84:
            t = number(rng, st) + rng.choice(["", " "]) + rng.choice(["A", "V", "H", "L", "P", "C", "F", "t", "U", "o", "d", "n"] if k == "7" else ["A", "V", "HZ", "KG", "RPM", "MIN"])
        elif r < 0.88:
            t = number(rng, st) + " " + number(rng, st)
        elif r < 0.90:
            t = rng.choice(["-", "--", "---", "----", "-.-", "_ _ _", "= =", "-0-", "- - -", "88.8", "8888", "000", "0.0", "00:00", "88:88", "1", "0", "-1"])
        else:
            pool = "0123456789" * 6 + ("AbCdEFHhLnoPrtUyJcqIGS-_" if k == "7" else "ABCDEFGHIJKLMNOPQRSTUVWXYZ-+/")
            t = "".join(rng.choice(pool) for _ in range(rng.randint(1, 8)))
            if st.dp_slot and rng.random() < 0.4:
                i = rng.randint(1, len(t))
                t = t[:i] + "." + t[i:]
        t = " ".join(t.split())
        ok = all((c in segs or c in ".:") for c in t)
        if st.dsegfont:  # the fonts' glyph coverage: digits and marks (and, for the 14-segment fonts, capitals)
            ok = ok and all(c in "0123456789 .:-" or (k == "14" and c.isupper()) for c in t)
        ok = ok and (st.dp_slot or "." not in t) and (st.colon or ":" not in t)
        if ok and 0 < len(t) <= 13 and t not in (".", ":"):
            return t
    return number(rng, st).replace(".", "")


# ---------------------------------------------------------------------------------------------------- distractors
def draw_icon(dr: ImageDraw.ImageDraw, x: float, y: float, s: float, col: tuple, rng: random.Random) -> None:
    kind = rng.choice(["battery", "bars", "arrow", "ring", "triangle", "wifi", "box", "heart", "dots", "lock"])
    w = max(1, int(s * 0.07))
    if kind == "battery":
        dr.rectangle([x, y, x + s * 1.2, y + s * 0.6], outline=col, width=w)
        dr.rectangle([x + s * 1.2, y + s * 0.18, x + s * 1.3, y + s * 0.42], fill=col)
        for k in range(rng.randint(1, 3)):
            dr.rectangle([x + s * (0.1 + 0.33 * k), y + s * 0.1, x + s * (0.35 + 0.33 * k), y + s * 0.5], fill=col)
    elif kind == "bars":
        for k in range(4):
            dr.rectangle([x + k * s * 0.3, y + s - s * (0.25 + 0.25 * k), x + k * s * 0.3 + s * 0.2, y + s], fill=col)
    elif kind == "arrow":
        dr.polygon([(x, y + s * 0.5), (x + s * 0.5, y), (x + s * 0.5, y + s * 0.3), (x + s, y + s * 0.3), (x + s, y + s * 0.7), (x + s * 0.5, y + s * 0.7), (x + s * 0.5, y + s)], fill=col)
    elif kind == "ring":
        dr.ellipse([x, y, x + s, y + s], outline=col, width=w * 2)
    elif kind == "triangle":
        dr.polygon([(x, y + s), (x + s, y + s), (x + s / 2, y)], fill=col if rng.random() < 0.5 else None, outline=col)
    elif kind == "wifi":
        for k in (1, 2, 3):
            r = s * k / 3
            dr.arc([x + s / 2 - r, y + s - r, x + s / 2 + r, y + s + r], 215, 325, fill=col, width=w * 2)
    elif kind == "box":
        dr.rectangle([x, y, x + s, y + s], outline=col, width=w * 2)
        dr.line([x, y, x + s, y + s], fill=col, width=w)
    elif kind == "heart":
        dr.ellipse([x, y, x + s * 0.55, y + s * 0.55], fill=col)
        dr.ellipse([x + s * 0.45, y, x + s, y + s * 0.55], fill=col)
        dr.polygon([(x + s * 0.03, y + s * 0.4), (x + s * 0.97, y + s * 0.4), (x + s / 2, y + s)], fill=col)
    elif kind == "dots":
        for k in range(3):
            dr.ellipse([x + k * s * 0.4, y + s * 0.4, x + k * s * 0.4 + s * 0.2, y + s * 0.6], fill=col)
    else:
        dr.rectangle([x, y + s * 0.4, x + s * 0.8, y + s], fill=col)
        dr.arc([x + s * 0.1, y, x + s * 0.7, y + s * 0.8], 180, 360, fill=col, width=w * 2)


_FONT_CACHE: dict = {}


def label_font(rng: random.Random, size: int):
    size = min(size, 160)
    root = os.environ.get("ONEOCR_FONT_ROOT", "")
    files = sorted(Path(root).glob("ofl/*/*.ttf")) if root else []
    if not files:
        return ImageFont.load_default(size)
    key = (rng.randrange(1 << 30) % len(files), size)
    if key not in _FONT_CACHE:
        try:
            _FONT_CACHE[key] = ImageFont.truetype(str(files[key[0]]), size)
        except OSError:
            _FONT_CACHE[key] = ImageFont.load_default(size)
    return _FONT_CACHE[key]


LABELS = ["°C", "°F", "kg", "lb", "V", "A", "Hz", "RPM", "MIN", "SEC", "TEMP", "HOLD", "MAX", "MIN", "AUTO", "kWh", "%", "PM", "AM", "SET", "TARE", "ZERO", "BATT", "mmHg",
          "SYS", "DIA", "PULSE", "TIME", "HR", "km/h", "ml", "OUT", "IN", "STABLE", "NET", "GROSS", "MODE", "TIMER"]  # fmt: skip


def line_distractors(img: np.ndarray, box: tuple, st: Style, rng: random.Random) -> np.ndarray:
    """Icons, legends and window edges beside a line, in the display's ink or in contrast to it, kept clear of the line's box."""
    H, W, _ = img.shape
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    x0, y0, x1, y1 = box
    h = st.h
    col = tuple(int(c) for c in (st.fg if st.tech != "lcd" else st.fg))
    n = rng.choice([1, 1, 2, 3])
    for _ in range(n):
        s = h * rng.uniform(0.2, 0.55)
        side = rng.choice(["l", "r", "t", "b"])
        if side == "l" and x0 > s * 2.2:
            draw_icon(dr, rng.uniform(2, x0 - s * 1.6), rng.uniform(y0, y1 - s), s, col, rng)
        elif side == "r" and W - x1 > s * 2.2:
            dr.text((rng.uniform(x1 + h * 0.3, max(x1 + h * 0.3, W - s * 3)), rng.uniform(y0, y1 - s * 1.2)), rng.choice(LABELS), font=label_font(rng, max(7, int(s * 1.3))), fill=col)
        elif side == "t" and y0 > s * 1.8:
            draw_icon(dr, rng.uniform(0, max(1, W - s * 1.5)), rng.uniform(1, y0 - s * 1.3), s, col, rng)
        elif side == "b" and H - y1 > s * 1.8:
            dr.text((rng.uniform(0, W * 0.6), rng.uniform(y1 + h * 0.1, max(y1 + h * 0.11, H - s * 1.3))), rng.choice(LABELS), font=label_font(rng, max(7, int(s * 1.2))), fill=col)
    if rng.random() < 0.3:  # the edge of the window or a bezel line
        edge = tuple(int(c) for c in (np.array(st.bg) * rng.uniform(0.2, 0.6)))
        if rng.random() < 0.5:
            xx = int(rng.uniform(0.0, 0.12) * W) if rng.random() < 0.5 else int(W - rng.uniform(0.0, 0.12) * W)
            dr.line([xx, 0, xx, H], fill=edge, width=max(1, int(h * 0.05)))
        else:
            yy = int(rng.uniform(0.0, 0.1) * H) if rng.random() < 0.5 else int(H - rng.uniform(0.0, 0.1) * H)
            dr.line([0, yy, W, yy], fill=edge, width=max(1, int(h * 0.05)))
    return np.asarray(im, dtype=np.float32)


# ---------------------------------------------------------------------------------------------------- lines
SEVERITY = {"train": [("clean", 0.2), ("light", 0.3), ("photo", 0.38), ("heavy", 0.12)], "dp": [("clean", 0.2), ("light", 0.3), ("photo", 0.5)]}


def make_line(seed: int, idx: int, split: str = "train") -> dict | None:
    rng, nrng = rngs(seed, idx, split)
    is_ep = split.startswith("ep-")  # big-readout lines: wide cells, big points, dates and times
    small_dp = split.startswith("dp2-")  # small, faint points on tilted, tightly cropped lines (what meter photos show at the reader's input size)
    dp_mode = ("held" if split in ("dp-held", "ep-held") else "train") if (split.startswith(("dp-", "dp2-")) or is_ep) else None  # these splits draw train-pocket styles
    # dp-conf: only readings without a point, on glass whose unlit points are drawn clearly (the distractor the model must not read as a point)
    st = sample_style(rng, "train" if dp_mode else split)
    if is_ep:
        text, kind = ep_text(rng, st)
        apply_ep_style(st, rng, dp_mode, kind)
    elif dp_mode:
        apply_dp_style(st, rng, dp_mode)
        if small_dp:
            # a point of 1.6-3.6 px at the 32 px input (segment thickness there is 2.3-3.6 px), faint to clear, never wider than the strokes
            st.dp_size = float(np.clip(rng.uniform(1.6, 3.6) / max(1.0, st.t * 21.0), 0.5, 1.4))
            st.dp_gain = rng.uniform(0.3, 0.95)
            st.dp_blur = rng.choice([0.0, rng.uniform(0.0, 0.02)])
            st.dp_dy = rng.uniform(-0.3, 0.2)
            st.dp_dx = rng.uniform(-0.3, 0.3)
        if split == "dp-conf":
            st.ghost = max(st.ghost, rng.uniform(0.1, 0.25))
            st.dp_ghost = max(st.dp_ghost, rng.uniform(1.2, 2.4))
            text = dp_text(rng, st, no_point=True)
        else:
            text = dp_text(rng, st) if rng.random() < 0.85 else sample_text(rng, st, "train")
    if not dp_mode:
        text = sample_text(rng, st, split)
    elif not is_ep:
        if not all((c in (SEG7 if st.kind == "7" else SEG14) or c in ".:") for c in text.replace(" ", "")) or (st.kind == "7" and not st.colon and ":" in text):
            text = dp_text(rng, st).split(" ")[0].replace(":", "")
    d = draw(text, st, rng, pad_left=rng.choice([0, 0, 1, 2, 3]), pad_right=rng.choice([0, 0, 1, 2]), margin=rng.uniform(0.4, 1.2))
    c = compose(d, st, rng)
    opts = {"tilt": rng.choice([3.0, 8.0, 16.0]), "tight": rng.random() < 0.5} if small_dp else {}
    sev_table = SEVERITY["dp"] if dp_mode else SEVERITY["train"]  # no heavy blur on decimal-point lines: it erases the point and leaves the label unsupported
    if not (dp_mode and "." in text):
        return _finish(c["image"], list(c["box"]), text, st, rng, nrng, sev_table, **opts)
    # a decimal-point line is kept only when its point is visible in the finished crop: the same crop is made again with the point unlit (same random
    # draws, same degradation) and the two must differ by at least DP_MIN_DIFF gray levels somewhere, so no label rests on a point nobody could see
    r = _finish(c["image"], list(c["box"]), text, st, copy.deepcopy(rng), copy.deepcopy(nrng), sev_table, **opts)
    if r is None:
        return None
    d2 = dict(d, lit=d["lit_main"], dp_lit=np.zeros_like(d["dp_lit"]))
    r2 = _finish(compose(d2, st, rng)["image"], list(c["box"]), text, st, copy.deepcopy(rng), copy.deepcopy(nrng), sev_table, **opts)
    if r2 is None or r2["gray"].shape != r["gray"].shape:
        return None
    diff = np.abs(r["gray"].astype(np.int16) - r2["gray"].astype(np.int16)).max()
    if diff < DP_MIN_DIFF:
        return None
    r["dp_diff"] = int(diff)
    return r


DP_MIN_DIFF = 18


def _finish(
    img: np.ndarray, box: list, text: str, st: Style, rng: random.Random, nrng: np.random.Generator, sev_table: list, tilt: float = 3.0, tight: bool = False
) -> dict | None:
    """Distractors, camera chain and the crop the reading stage would cut, from a composed display image. `tilt` is the largest rotation in
    degrees; `tight` cuts like an ink strip (a sliver of margin above and below) instead of the looser truth-box crop."""
    if rng.random() < 0.38:
        img = line_distractors(img, tuple(box), st, rng)
    sev = rng.choices([s for s, _ in sev_table], [w for _, w in sev_table])[0]
    H, W, _ = img.shape
    quad = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]], dtype=np.float64)
    if sev in ("photo", "heavy") or (sev == "light" and rng.random() < 0.4) or tilt > 3.0:
        src, dst = ph.corner_jitter(W, H, nrng, nrng.uniform(0.0, 0.05 if sev != "heavy" else 0.09), rot_deg=nrng.uniform(0.0, tilt))
        hm = ph.homography(src, dst)
        bgc = np.array(st.bg, dtype=np.float32)
        img = ph.warp(img, hm, (W, H), bgc)
        quad = ph.apply_h(hm, quad)
    img, par = ph.photo(img, nrng, sev, extent=min(1.0, st.h / 40.0))
    x0, y0 = quad.min(0)
    x1, y1 = quad.max(0)
    hh = st.h
    cx0 = x0 - hh * rng.uniform(0.12, 0.7) - 0.0
    cx1 = x1 + hh * rng.uniform(0.12, 0.7)
    vm = (0.0, 0.1) if tight else (0.08, 0.4)
    cy0 = y0 - hh * rng.uniform(*vm)
    cy1 = y1 + hh * rng.uniform(*vm)
    ix0, iy0, ix1, iy1 = max(0, int(cx0)), max(0, int(cy0)), min(W, math.ceil(cx1)), min(H, math.ceil(cy1))
    if ix1 - ix0 < 8 or iy1 - iy0 < 8:
        return None
    crop = img[iy0:iy1, ix0:ix1]
    gray = crop @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    ow = max(8, round(gray.shape[1] * OUT_H / gray.shape[0]))
    if ow > 1400:
        return None
    im = Image.fromarray(np.clip(gray + 0.5, 0, 255).astype(np.uint8)).resize((ow, OUT_H), Image.BICUBIC)
    return {"gray": np.asarray(im, dtype=np.uint8), "text": text, "style": st.describe(), "photo": par, "severity": sev, "h_px": round(st.h, 1)}


# ---------------------------------------------------------------------------------------------------- packs
_G: dict = {}


def _init(seed: int, split: str) -> None:
    _G["seed"], _G["split"] = seed, split


def _line_task(idx: int):
    try:
        return idx, make_line(_G["seed"], idx, _G["split"])
    except Exception as e:  # a bad draw must not stop a pack; it is counted
        return idx, {"error": repr(e)}


def build_lines(split: str, n: int, seed: int, out: Path, name: str, jobs: int, shard: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pool_ctx = mp.get_context("fork")
    done = 0
    for s0 in range(0, n, shard):
        sidx = s0 // shard
        d = out / f"{name}-s{sidx:02d}"
        if (d / "labels.jsonl").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        idxs = range(s0, min(n, s0 + shard))
        rows, off, errors, dropped = [], 0, 0, 0
        with pool_ctx.Pool(jobs, initializer=_init, initargs=(seed, split)) as pool, open(d / "clean.u8.part", "wb") as fb:
            for idx, r in pool.imap(_line_task, idxs, chunksize=64):
                if r is None:
                    dropped += 1
                    continue
                if "error" in r:
                    errors += 1
                    continue
                g = r["gray"]
                fb.write(g.tobytes())
                rows.append({"id": f"{name}-{idx:07d}", "text": r["text"], "off": off, "h": OUT_H, "w": int(g.shape[1]), "rtl": False, "vertical": False,
                             "src": "seg7", "font": f"{r['style']['kind']}-{r['style']['tech']}-{r['style']['shape']}", "severity": r["severity"], "h_px": r["h_px"]})  # fmt: skip
                off += g.size
        (d / "clean.u8.part").rename(d / "clean.u8")
        (d / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        done += len(rows)
        print(f"{d.name}: {len(rows)} lines ({dropped} dropped, {errors} errors)", flush=True)
    man = {"generator": "gen.seg7", "split": split, "seed": seed, "n_requested": n, "name": name, "label_provenance": "exact-truth procedural seven/fourteen-segment renderer (no fonts, no models)"}
    (out / f"{name}.manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


def build_png(split: str, n: int, seed: int, out: Path, jobs: int) -> None:
    """Line crops as PNG files plus labels.jsonl (the layout `eval.ms_lines.DevSet` reads): validation and calibration lines."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    with mp.get_context("fork").Pool(jobs, initializer=_init, initargs=(seed, split)) as pool:
        for idx, r in pool.imap(_line_task, range(n), chunksize=32):
            if r is None or "error" in r:
                continue
            g = r["gray"]
            lid = f"seg7-{split}-{seed}-{idx:06d}"
            Image.fromarray(g, mode="L").save(out / "images" / f"{lid}.png")
            rows.append({"id": lid, "text": r["text"], "vis": r["text"], "w": int(g.shape[1]), "h": OUT_H, "lang": "seg7", "degr": r["severity"], "vertical": False,
                         "src": "seg7", "font": f"{r['style']['kind']}-{r['style']['tech']}-{r['style']['shape']}"})  # fmt: skip
    (out / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} lines -> {out}", flush=True)


def sheet(split: str, n: int, seed: int, out: Path) -> None:
    items = []
    i = 0
    while len(items) < n:
        r = make_line(seed, i, split)
        i += 1
        if r is not None:
            items.append(r)
    wmax = max(r["gray"].shape[1] for r in items)
    rowh = OUT_H + 14
    canvas = Image.new("L", (wmax + 8, rowh * len(items)), 255)
    dr = ImageDraw.Draw(canvas)
    for k, r in enumerate(items):
        canvas.paste(Image.fromarray(r["gray"]), (4, k * rowh + 12))
        dr.text((4, k * rowh), f"{r['text']!r}  {r['style']['tech']} {r['style']['kind']} {r['style']['shape']} {r['severity']} h={r['h_px']}", fill=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)


# ---------------------------------------------------------------------------------------------------- panels
def scene_background(W: int, H: int, nrng: np.random.Generator) -> np.ndarray:
    base = nrng.uniform(40, 230, 3)
    a = nrng.uniform(-0.5, 0.5)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = 1 + a * ((xx / W - 0.5) * np.cos(nrng.uniform(0, 6.28)) + (yy / H - 0.5))
    img = base[None, None, :] * g[..., None]
    tex = ph.gaussian_filter(nrng.standard_normal((H, W)).astype(np.float32), nrng.uniform(1, 6)) * nrng.uniform(2, 14)
    if nrng.random() < 0.4:  # wood-ish stripes
        img = img * (1 + 0.06 * np.sin(yy / nrng.uniform(3, 12) + tex * 0.3))[..., None]
    return img + tex[..., None]


def make_panel(seed: int, idx: int, split: str, tech_group: str, photo: bool, nrows: int | None = None, quarter_turns: bool = True, big: bool = False) -> dict:
    """One panel photo: a device body with a display window of 1-3 rows, legends and icons, buttons, on a scene, then the camera chain.
    tech_group: lcd (lcd, lcdneg) or led (led, vfd)."""
    rng, nrng = rngs(seed, idx, split + "/panel")
    techs = ["lcd", "lcd", "lcdneg"] if tech_group == "lcd" else ["led", "led", "vfd"]
    tech = rng.choice(techs)
    W = rng.randint(640, 1500)
    H = int(W * rng.uniform(0.62, 1.0))
    nrows = nrows or rng.choice([1, 1, 2, 3])
    base_h = W * rng.uniform(0.07, 0.18) / (1.0 if nrows == 1 else 1.0 + 0.4 * (nrows - 1))
    kind = rng.choices(["7", "14"], [0.82, 0.18])[0]
    if big:  # a plain panel with one or two very large readouts (10-20 % of the page height) and a few printed legends
        nrows = rng.choice([1, 1, 1, 2])
        H = rng.randint(600, 1400)
        W = int(H * rng.uniform(0.75, 1.5))
        base_h = H * rng.uniform(0.12, 0.24) / (1.0 if nrows == 1 else 1.4)
        kind = rng.choices(["7", "14"], [0.9, 0.1])[0]
        tech = rng.choice(["lcd", "lcd", "lcd", "lcdneg", "led"])
    st0 = sample_style(rng, split, h=base_h, kind=kind, tech=tech)
    if big:
        apply_ep_style(st0, rng, "train", "dec", palette=True)
    rows = []
    for r in range(nrows):
        st = Style(**{**st0.__dict__})
        st.h = base_h * (1.0 if r == 0 else rng.uniform(0.35, 0.7))
        if big:
            text, ekind = ep_text(rng, st)
            apply_ep_style(st, rng, "train", ekind, palette=False)
        else:
            text = sample_text(rng, st, split)
        # the digit count is limited by the window width: shrink text if needed
        d = draw(text, st, rng, pad_left=rng.choice([0, 0, 1, 2]), pad_right=rng.choice([0, 0, 1]), margin=0.25)
        c = compose(d, st, rng)
        rows.append((st, text, c))
    win_w = max(c["image"].shape[1] for _, _, c in rows) + int(base_h * rng.uniform(0.5, 1.6))
    gap = int(base_h * rng.uniform(0.15, 0.6))
    win_h = sum(c["image"].shape[0] for _, _, c in rows) + gap * (nrows - 1) + int(base_h * rng.uniform(0.3, 0.9))
    if win_w > W * 0.92:  # too wide: scale the panel up instead
        W = int(win_w / 0.8)
        H = H if big else int(max(H, W * 0.62))
    win = np.broadcast_to(np.array(st0.bg, dtype=np.float32), (win_h, win_w, 3)).copy()
    quads = []
    ignore: list = []  # printed legends: real text that is not a display line, so neither a line nor background for the detector
    y = int(base_h * rng.uniform(0.12, 0.4))
    align = rng.choice(["right", "left", "center"])
    for st, text, c in rows:
        im = c["image"]
        ph_, pw_ = im.shape[:2]
        x = {"right": win_w - pw_ - int(base_h * 0.2), "left": int(base_h * 0.2), "center": (win_w - pw_) // 2}[align]
        x = max(0, x)
        hh_, ww_ = min(ph_, win_h - y), min(pw_, win_w - x)
        if hh_ > 0 and ww_ > 0:
            win[y : y + hh_, x : x + ww_] = im[:hh_, :ww_]
        bx0, by0, bx1, by1 = c["box"]
        quads.append({"text": text, "quad": [[x + bx0, y + by0], [x + bx1, y + by0], [x + bx1, y + by1], [x + bx0, y + by1]], "kind": st.kind, "tech": st.tech, "h": round(st.h, 1)})
        y += ph_ + gap
    # legends and icons inside the window (not part of the truth)
    wim = Image.fromarray(np.clip(win, 0, 255).astype(np.uint8))
    wd = ImageDraw.Draw(wim)
    col = tuple(int(c) for c in st0.fg)
    for _ in range(rng.choice([0, 1, 2]) if big else rng.choice([0, 1, 2, 3, 4])):
        s = base_h * rng.uniform(0.18, 0.4)
        x = rng.uniform(2, max(3, win_w - s * 3))
        yy = rng.choice([rng.uniform(1, base_h * 0.15), rng.uniform(win_h - s * 1.6, win_h - 2)])
        if rng.random() < 0.5:
            draw_icon(wd, x, yy, s, col, rng)
        else:
            f = label_font(rng, max(8, int(s * 1.2)))
            lab = rng.choice(LABELS)
            wd.text((x, yy), lab, font=f, fill=col)
            bb = wd.textbbox((x, yy), lab, font=f)
            ignore.append([bb[0] - 1, bb[1] - 1, bb[2] + 1, bb[3] + 1, "win"])
    win = np.asarray(wim, dtype=np.float32)
    # scene
    scene = scene_background(W, H, nrng)
    bw, bh = win_w + int(win_w * rng.uniform(0.15, 0.5)), win_h + int(win_h * rng.uniform(0.5, 1.6))
    if bw > W * 0.97:
        bw = int(W * 0.97)
    if bh > H * 0.97:
        bh = int(H * 0.97)
    if big:  # the device fills most of the picture, as in a close photo of a meter
        bw = int(min(W * 0.97, max(win_w * 1.2, W * rng.uniform(0.6, 0.97))))
        bh = int(min(H * 0.97, max(win_h * 1.4, H * rng.uniform(0.6, 0.97))))
    bx, by = rng.randint(0, max(0, W - bw)), rng.randint(0, max(0, H - bh))
    body_col = nrng.uniform(10, 235, 3) if rng.random() < 0.8 else np.array([rng.randint(0, 40)] * 3, dtype=np.float64)
    sim = Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8))
    sd = ImageDraw.Draw(sim)
    sd.rounded_rectangle([bx, by, bx + bw, by + bh], radius=int(min(bw, bh) * 0.06), fill=tuple(int(c) for c in body_col))
    wx = bx + (bw - win_w) // 2
    wy = by + int(bh * rng.uniform(0.08, 0.3)) if not big else by + int(max(0, bh - win_h) * rng.uniform(0.05, 0.7))
    bez = int(base_h * rng.uniform(0.1, 0.3))
    sd.rectangle([wx - bez, wy - bez, wx + win_w + bez, wy + win_h + bez], fill=tuple(int(c) for c in (np.array(body_col) * rng.uniform(0.1, 0.6))))
    # buttons and stickers on the body
    yb = wy + win_h + bez + int(bh * 0.06)
    nb = rng.randint(0, 5)
    for k in range(nb):
        rx = bx + bw * (k + 1) / (nb + 1)
        r = min(bw, bh) * rng.uniform(0.03, 0.07)
        if yb + 2 * r < by + bh:
            sd.ellipse([rx - r, yb, rx + r, yb + 2 * r], fill=tuple(int(c) for c in nrng.uniform(20, 235, 3)), outline=(20, 20, 20))
            if rng.random() < 0.6:
                f = label_font(rng, max(8, int(r * 0.9)))
                lab = rng.choice(LABELS)
                pos = (rx - r, yb + 2 * r + 2)
                sd.text(pos, lab, font=f, fill=tuple(255 - int(c) for c in body_col))
                bb = sd.textbbox(pos, lab, font=f)
                ignore.append([bb[0] - 1, bb[1] - 1, bb[2] + 1, bb[3] + 1, "scene"])
    scene = np.asarray(sim, dtype=np.float32)
    scene[wy : wy + win_h, wx : wx + win_w] = win
    quads = [{**q, "quad": [[px + wx, py + wy] for px, py in q["quad"]]} for q in quads]
    ignore = [[b[0] + (wx if b[4] == "win" else 0), b[1] + (wy if b[4] == "win" else 0), b[2] + (wx if b[4] == "win" else 0), b[3] + (wy if b[4] == "win" else 0)] for b in ignore]
    par: dict = {}
    sev = "clean"
    if photo:
        sev = rng.choice(["photo", "photo", "heavy"])
    # the full scene gets the camera geometry
    hm = np.eye(3)
    if photo:
        src, dst = ph.corner_jitter(W, H, nrng, nrng.uniform(0.02, 0.12 if sev == "photo" else 0.2), rot_deg=nrng.uniform(0.0, 12.0))
        hm = ph.homography(src, dst)
        scene = ph.warp(scene, hm, (W, H), scene.reshape(-1, 3).mean(0))
    scene, par = ph.photo(scene, nrng, sev, extent=min(1.5, base_h / 40.0))
    out_quads = []
    for q in quads:
        pts = ph.apply_h(hm, np.array(q["quad"], dtype=np.float64))
        out_quads.append({**q, "quad": pts})
    ign_out = []
    for b in ignore:
        pts = ph.apply_h(hm, np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], dtype=np.float64))
        ign_out.append([float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())])
    turns = 0
    if photo and quarter_turns and rng.random() < 0.35:
        turns = rng.choice([1, 2, 3])
        # np.rot90 turns counter-clockwise; a point (x, y) of a W x H image maps accordingly
        for _ in range(turns):
            Hc, Wc, _ = scene.shape
            scene = np.rot90(scene)
            for q in out_quads:
                pts = q["quad"]
                q["quad"] = np.stack([pts[:, 1], Wc - pts[:, 0]], 1)
            ign_out = [[b[1], Wc - b[2], b[3], Wc - b[0]] for b in ign_out]
    for q in out_quads:
        pts = np.asarray(q["quad"])
        q["quad"] = [[round(float(a), 2), round(float(b), 2)] for a, b in pts]
        q["text_unit"] = "line"
    Hc, Wc, _ = scene.shape
    return {"image": np.clip(scene + 0.5, 0, 255).astype(np.uint8), "lines": out_quads, "turns_ccw": turns, "photo": par, "severity": sev, "size": [Wc, Hc], "tech": tech, "kind": kind,
            "ignore": [[round(v, 1) for v in b] for b in ign_out]}


def rectify_line(img: np.ndarray, quad: list, turns: int = 0) -> np.ndarray | None:
    """Upright 48 px crop of a truth line: the quad's four corners (reading order after any quarter turn: for a panel turned counter-clockwise
    `turns` times, the line's left-to-right direction points up/left/down) are mapped to a rectangle with margins, as the page stage would straighten it."""
    q = np.array(quad, dtype=np.float64)
    # the reading direction after k counter-clockwise quarter turns: rotate the corner order back so that corner 0 is the line's top-left
    q = np.roll(q, -turns if turns else 0, axis=0) if turns else q
    wq = np.linalg.norm(q[1] - q[0])
    hq = np.linalg.norm(q[3] - q[0])
    if wq < 4 or hq < 4:
        return None
    mh, mv = 0.35 * hq, 0.25 * hq
    ow = int(round(wq + 2 * mh))
    oh = int(round(hq + 2 * mv))
    ux, uy = (q[1] - q[0]) / wq, (q[3] - q[0]) / hq
    src = np.array([q[0] - ux * mh - uy * mv, q[1] + ux * mh - uy * mv, q[2] + ux * mh + uy * mv, q[3] - ux * mh + uy * mv])
    dst = np.array([[0, 0], [ow, 0], [ow, oh], [0, oh]], dtype=np.float64)
    hm = ph.homography(src, dst)
    gray = (img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32))
    pil = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
    inv = np.linalg.inv(hm)
    coeffs = tuple((inv / inv[2, 2]).ravel()[:8])
    crop = pil.transform((ow, oh), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    nw = max(8, round(ow * OUT_H / oh))
    return np.asarray(crop.resize((nw, OUT_H), Image.BICUBIC), dtype=np.uint8)


def draw_truth(img: np.ndarray, lines: list) -> Image.Image:
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for q in lines:
        pts = [tuple(p) for p in q["quad"]]
        dr.polygon(pts, outline=(255, 0, 255))
        dr.text((pts[0][0], max(0, pts[0][1] - 12)), q["text"], fill=(255, 0, 255))
    return im


def build_panels(split: str, seed: int, out: Path, counts: dict[str, int]) -> None:
    """Writes <out>/<set>/{pages,truth,lines,overlay}/: page PNGs, truth JSON (+ .txt, one line per display line), upright 48 px crops of every line
    and an overlay of the truth quads (for looking at)."""
    base = 0
    for key, n in counts.items():
        group, variant = key.split("-")
        name = f"seg7-{split}-{key}"
        for sub in ("pages", "truth", "lines/images", "overlay"):
            (out / name / sub).mkdir(parents=True, exist_ok=True)
        labels = []
        for k in range(n):
            idx = base + k
            r = make_panel(seed, idx, split, group, variant == "photo")
            pid = f"{name}-{k:03d}"
            Image.fromarray(r["image"]).save(out / name / "pages" / f"{pid}.png")
            truth = {"id": pid, "size": r["size"], "lines": [], "turns_ccw": r["turns_ccw"], "severity": r["severity"], "photo": r["photo"], "tech": r["tech"], "kind": r["kind"],
                     "truth_method": "generator: the displayed text and its cell box are the generator's own inputs; no OCR"}  # fmt: skip
            for j, q in enumerate(r["lines"]):
                crop = rectify_line(r["image"], q["quad"], r["turns_ccw"])
                lid = f"{pid}-l{j}"
                if crop is not None:
                    Image.fromarray(crop, mode="L").save(out / name / "lines" / "images" / f"{lid}.png")
                    labels.append({"id": lid, "text": q["text"], "vis": q["text"], "w": int(crop.shape[1]), "h": OUT_H, "lang": "seg7", "degr": r["severity"], "vertical": False,
                                   "src": "seg7", "font": f"{q['kind']}-{q['tech']}", "sha256": hashlib.sha256((out / name / "lines" / "images" / f"{lid}.png").read_bytes()).hexdigest()})  # fmt: skip
                truth["lines"].append({"text": q["text"], "quad": q["quad"], "kind": q["kind"], "tech": q["tech"], "digit_px": q["h"]})
            (out / name / "truth" / f"{pid}.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
            (out / name / "truth" / f"{pid}.txt").write_text("\n".join(l["text"] for l in truth["lines"]) + "\n", encoding="utf-8")
            draw_truth(r["image"], r["lines"]).save(out / name / "overlay" / f"{pid}.png")
        (out / name / "lines" / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels), encoding="utf-8")
        base += 10000
        print(f"{name}: {n} panels, {len(labels)} line crops", flush=True)


def build_detpages(split: str, n: int, seed: int, out: Path, jobs: int, big: bool = False) -> None:
    """Display panels for the detector: <out>/<split>/images/<id>.png (upright, camera geometry only; the trainer applies the quarter turns) and
    truth/<id>.json with the line quads, the printed legends to ignore and the display window box."""
    (out / split / "images").mkdir(parents=True, exist_ok=True)
    (out / split / "truth").mkdir(parents=True, exist_ok=True)
    _G["big"] = big
    with mp.get_context("fork").Pool(jobs, initializer=_init, initargs=(seed, "train")) as pool:  # val panels use the training style pockets with their own seed
        todo = [i for i in range(n) if not (out / split / "truth" / f"disp-{split}-{i:06d}.json").exists()]  # resumable: the truth file is written last
        for idx, r in pool.imap(_panel_task, todo, chunksize=4):
            if r is None:
                continue
            pid = f"disp-{split}-{idx:06d}"
            Image.fromarray(r["image"]).save(out / split / "images" / f"{pid}.png")
            quads = [q["quad"] for q in r["lines"]]
            allp = np.array([p for q in quads for p in q])
            hh = max(q["h"] for q in r["lines"])
            win = [float(allp[:, 0].min() - 0.5 * hh), float(allp[:, 1].min() - 0.4 * hh), float(allp[:, 0].max() + 0.5 * hh), float(allp[:, 1].max() + 0.4 * hh)]
            (out / split / "truth" / f"{pid}.json").write_text(json.dumps({"id": pid, "size": r["size"], "lines": [{"quad": q["quad"], "text": q["text"]} for q in r["lines"]],
                                                                         "ignore": r["ignore"], "window": win, "tech": r["tech"], "severity": r["severity"]}), encoding="utf-8")
    print(f"{n} panels -> {out / split}", flush=True)


def _panel_task(idx: int):
    try:
        rng = random.Random(idx * 7 + _G["seed"])
        group = rng.choice(["lcd", "led"])
        photo = rng.random() < 0.75
        return idx, make_panel(_G["seed"], idx, _G["split"], group, photo, quarter_turns=False, big=_G.get("big", False))
    except Exception as e:  # a bad draw must not stop the set
        print("panel", idx, repr(e), flush=True)
        return idx, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lines", "panels", "sheet", "png", "detpages"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20268001)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="seg7_train")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--shard", type=int, default=30000)
    ap.add_argument("--big", action="store_true", help="detpages: plain panels with very large readouts")
    ap.add_argument("--counts", default="lcd-clean=30,led-clean=30,lcd-photo=30,led-photo=30")
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd == "lines":
        build_lines(a.split, a.n, a.seed, out, a.name, a.jobs, a.shard)
    elif a.cmd == "detpages":
        build_detpages(a.split, a.n, a.seed, out, a.jobs, a.big)
    elif a.cmd == "png":
        build_png(a.split, a.n, a.seed, out, a.jobs)
    elif a.cmd == "sheet":
        sheet(a.split, a.n, a.seed, out)
    else:
        build_panels(a.split, a.seed, out, {k: int(v) for k, v in (x.split("=") for x in a.counts.split(","))})


if __name__ == "__main__":
    sys.exit(main())
