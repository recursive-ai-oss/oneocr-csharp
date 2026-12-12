"""Procedural seven- and fourteen-segment displays: styles, glyph tables, layout, and the LCD / LED / VFD look.

The renderer draws every segment as a polygon (slant, thickness, gap, end shape), so the truth of a rendered display is exactly the text
it was asked to show and no font licence is involved. A display is a row of cells: digit/letter cells (with a decimal-point slot),
narrow colon cells, small degree rings. Unlit segments are drawn as "ghosts" the way a liquid-crystal glass shows them. Light-emitting
technologies (LED, VFD) add glow, bloom and, for VFD, the anode mesh.

Styles are sampled from a split-specific pocket of parameter ranges (`train`, `dev`, `sealed`): the pockets differ in segment end shapes,
slant, proportions and colour families, so a model is judged on display designs it never saw.

Public entry points: `sample_style`, `draw_display`.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

SEG7 = {
    "0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg", "5": "acdfg", "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg",
    "A": "abcefg", "b": "cdefg", "C": "adef", "c": "deg", "d": "bcdeg", "E": "adefg", "F": "aefg", "G": "acdef", "H": "bcefg", "h": "cefg",
    "I": "ef", "J": "bcde", "L": "def", "n": "ceg", "o": "cdeg", "O": "abcdef", "P": "abefg", "q": "abcfg", "r": "eg", "S": "acdfg",
    "t": "defg", "U": "bcdef", "u": "cde", "y": "bcdfg", "-": "g", "_": "d", "=": "dg", "°": "abfg", " ": "",
}  # fmt: skip
# fourteen segments: a top, b upper right, c lower right, d bottom, e lower left, f upper left, g middle left, G middle right (written "m" below),
# h upper-left diagonal, i upper centre, j upper-right diagonal, k lower-left diagonal, l lower centre, n lower-right diagonal
SEG14 = {
    "0": "abcdef", "1": "bc", "2": "abdegm", "3": "abcdm", "4": "bcfgm", "5": "acdfgm", "6": "acdefgm", "7": "abc", "8": "abcdefgm",
    "9": "abcdfgm", "A": "abcefgm", "B": "abcdilm", "C": "adef", "D": "abcdil", "E": "adefgm", "F": "aefgm", "G": "acdefm", "H": "bcefgm",
    "I": "adil", "J": "bcde", "K": "efgjn", "L": "def", "M": "bcefhj", "N": "bcefhn", "O": "abcdef", "P": "abefgm", "Q": "abcdefn",
    "R": "abefgmn", "S": "acdfgm", "T": "ail", "U": "bcdef", "V": "efjk", "W": "bcefkn", "X": "hjkn", "Y": "hjl", "Z": "ajkd",
    "-": "gm", "+": "gmil", "/": "jk", "_": "d", "=": "dgm", "°": "abfgm", " ": "",
}  # fmt: skip
ALL7 = "abcdefg"
ALL14 = "abcdefghijklmn"

DEV_WORDS_7 = ["Err", "HELP", "LO", "HI", "OPEn", "SEt", "CoLd", "dOnE", "bAtt", "PASS", "FAIL", "OFF", "On", "dEL", "CAL", "rUn", "StoP"]
TRAIN_WORDS_7 = ["boot", "Auto", "Hold", "tArE", "Stab", "UPdAtE", "CLr", "Pro", "nO", "YES", "End", "Fill", "Cool", "Heat", "dry", "Lock", "Add",
                 "FAn", "SLEEP", "ShUt", "dAtA", "Good", "PLUS", "ErrOr", "UnitS", "PEAK", "Hz", "bAr", "tESt", "SCAn", "ready", "Stop"]  # fmt: skip
WORDS_14 = ["TEMP", "VOLUME", "STOP", "PLAY", "MENU", "ERROR", "READY", "LOADING", "MODE", "ENTER", "PRESS START", "HELLO", "OVEN", "TIMER",
            "DEFROST", "COOK", "WASH", "RINSE", "SPIN", "FM", "AM", "RADIO", "CD", "TRACK", "TUNER", "WELCOME", "DOOR", "OPEN", "CLOSED", "COLD",
            "HOT", "ZONE", "SET", "AUTO", "MANUAL", "ALARM", "SNOOZE", "WEATHER", "HUMIDITY", "PRESSURE", "SPEED", "FUEL", "TRIP", "ODO"]  # fmt: skip


def displayable(ch: str, kind: str) -> bool:
    return ch in (SEG7 if kind == "7" else SEG14) or ch in ".:"


# ---------------------------------------------------------------------------------------------------- styles
POCKETS = {
    # each pocket draws from its own bands: dev and sealed designs share no end shape, slant band or colour family with training where noted
    "train": dict(
        shapes=["hex", "rect", "round", "pointy", "chamfer"], slant=[(0, 6), (12, 16)], t=[(0.09, 0.14), (0.18, 0.21)], wr=[(0.5, 0.6), (0.68, 0.74)],
        gap=[(0.02, 0.05)], spacing=[(0.22, 0.4), (0.55, 0.7)], led_hue=["red", "green", "amber"], lcd_bg=["green", "gray"],
    ),
    "dev": dict(
        shapes=["hex", "rect", "round", "tapered", "chamfer"], slant=[(6, 12)], t=[(0.14, 0.18)], wr=[(0.6, 0.68)],
        gap=[(0.03, 0.055)], spacing=[(0.4, 0.55)], led_hue=["red", "blue", "white"], lcd_bg=["yellow", "gray", "green"],
    ),
    # tuning pocket: between train and dev (own hues and bands), for the second synthetic cut that model settings are tuned on
    "tune": dict(
        shapes=["hex", "round", "tapered", "pointy"], slant=[(4, 10), (13, 18)], t=[(0.11, 0.17)], wr=[(0.52, 0.62), (0.7, 0.76)], gap=[(0.025, 0.05)],
        spacing=[(0.3, 0.5)], led_hue=["red", "amber", "blue"], lcd_bg=["green", "yellow", "gray"],
    ),
    "sealed": dict(
        shapes=["pointy", "oval", "tapered", "hex"], slant=[(3, 9), (16, 21)], t=[(0.1, 0.16)], wr=[(0.44, 0.52), (0.74, 0.8)],
        gap=[(0.015, 0.03), (0.06, 0.08)], spacing=[(0.3, 0.5)], led_hue=["amber", "green", "cyan"], lcd_bg=["blue", "gray", "yellow"],
    ),
}  # fmt: skip


def _band(rng: random.Random, bands: list[tuple[float, float]]) -> float:
    lo, hi = rng.choice(bands)
    return rng.uniform(lo, hi)


LED_COLORS = {"red": (255, 40, 25), "green": (70, 255, 90), "amber": (255, 175, 20), "blue": (70, 140, 255), "white": (235, 245, 255), "cyan": (60, 235, 235)}
LCD_BG = {"green": (178, 196, 160), "gray": (196, 198, 194), "yellow": (214, 205, 150), "blue": (28, 64, 150)}


@dataclass
class Style:
    kind: str = "7"  # "7" or "14"
    tech: str = "lcd"  # lcd | lcdneg | led | vfd
    h: float = 40.0  # digit height in final pixels
    wr: float = 0.55  # digit width / height
    t: float = 0.13  # segment thickness / height
    gap: float = 0.03
    slant: float = 0.0  # degrees, top leans right
    shape: str = "hex"
    tip: float = 1.0  # hex tip length factor
    spacing: float = 0.3  # between cells / digit width
    dp: str = "sq"  # dp shape: sq | round
    dp_size: float = 1.3  # dp diameter / thickness
    dp_slot: bool = True  # the glass has a decimal point after every digit (so a dp is displayable)
    colon: bool = True  # a colon cell can be shown
    colon_gap: float = 1.0
    colon_size: float = 1.0  # colon dot size relative to a decimal point
    colon_tight: float = 1.0  # share of the digit spacing kept around a colon (clock faces squeeze it into a narrow gap)
    bg: tuple = (190, 200, 180)
    fg: tuple = (30, 30, 30)
    ghost: float = 0.1  # unlit segment strength
    glow: float = 0.0  # sigma / h of the emission glow
    glow_gain: float = 0.0
    white_core: float = 0.0
    shadow: tuple = (0.0, 0.0, 0.0)  # dx, dy (in t) and strength: LCD segments' offset shadow
    softness: float = 0.0  # edge blur sigma / h
    mesh: float = 0.0  # VFD mesh strength
    mesh_period: float = 3.0
    # decimal-point appearance, apart from the segments (the defaults leave a display unchanged; `apply_dp_style` sets them)
    dp_gain: float = 1.0  # lit dp strength relative to a lit segment
    dp_ghost: float = 1.0  # unlit (ghost) dp strength relative to the other ghost segments
    dp_blur: float = 0.0  # extra blur on the dp alone, sigma / h
    dp_dy: float = 0.0  # dp centre shift down, in segment thicknesses
    dp_dx: float = 0.0  # dp centre shift right, in dp diameters
    dsegfont: str = ""  # set when a licensed segment font draws the glyphs instead of polygons
    notes: dict = field(default_factory=dict)

    def describe(self) -> dict:
        d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items() if k != "notes"}
        return d


def sample_style(rng: random.Random, split: str = "train", h: float | None = None, kind: str | None = None, tech: str | None = None) -> Style:
    P = POCKETS[split]
    s = Style()
    s.kind = kind or rng.choices(["7", "14"], [0.8, 0.2])[0]
    s.tech = tech or rng.choices(["lcd", "lcdneg", "led", "vfd"], [0.45, 0.1, 0.33, 0.12])[0]
    s.h = h if h is not None else math.exp(rng.uniform(math.log(16), math.log(130)))
    s.wr = _band(rng, P["wr"]) * (1.05 if s.kind == "14" else 1.0)
    s.t = _band(rng, P["t"]) * (0.85 if s.kind == "14" else 1.0)
    s.gap = _band(rng, P["gap"])
    s.slant = _band(rng, P["slant"]) * (1 if rng.random() < 0.97 else -1)
    s.shape = rng.choice(P["shapes"])
    s.tip = rng.uniform(0.5, 1.0)
    s.spacing = _band(rng, P["spacing"])
    s.dp = rng.choice(["sq", "round"])
    s.dp_size = rng.uniform(1.0, 1.7)
    s.dp_slot = rng.random() < 0.9
    s.colon = rng.random() < 0.8
    s.colon_gap = rng.uniform(0.7, 1.6)
    if s.tech == "lcd":
        bgname = rng.choice(P["lcd_bg"])
        base = LCD_BG[bgname]
        jit = lambda: rng.uniform(-12, 12)  # noqa: E731
        s.bg = tuple(int(np.clip(c + jit(), 0, 255)) for c in base)
        dark = rng.uniform(8, 70)
        s.fg = (int(dark * rng.uniform(0.8, 1.2)), int(dark * rng.uniform(0.8, 1.2)), int(dark * rng.uniform(0.8, 1.2)))
        if rng.random() < 0.25:  # a coloured (blue, green, orange, teal) segment ink on pale glass, as colour-backlit panels show it
            hue = np.array(rng.choice([(40, 120, 230), (30, 170, 110), (240, 130, 30), (20, 160, 190), (150, 60, 200)]), dtype=np.float32)
            f = rng.uniform(0.45, 1.0)
            s.fg = tuple(int(b * (1 - f) + c * f) for b, c in zip(s.bg, hue))
        elif rng.random() < 0.2:  # faint, low-contrast glass
            f = rng.uniform(0.35, 0.65)
            s.fg = tuple(int(b * (1 - f) + c * f) for b, c in zip(s.bg, s.fg))
        s.ghost = rng.choice([0.0, rng.uniform(0.03, 0.12), rng.uniform(0.08, 0.25)])
        s.shadow = (rng.uniform(0.2, 0.6), rng.uniform(0.2, 0.6), rng.uniform(0.1, 0.35)) if rng.random() < 0.3 else (0, 0, 0)
        s.softness = rng.uniform(0.0, 0.015)
    elif s.tech == "lcdneg":
        s.bg = rng.choice([(20 + rng.randint(0, 25), 50 + rng.randint(0, 60), 130 + rng.randint(0, 70)), (rng.randint(5, 30),) * 3,
                           (rng.randint(10, 40), rng.randint(60, 110), rng.randint(30, 70))])  # fmt: skip
        s.fg = tuple(int(c) for c in (rng.uniform(205, 252), rng.uniform(215, 252), rng.uniform(205, 252)))
        s.ghost = rng.choice([0.0, rng.uniform(0.04, 0.1), rng.uniform(0.08, 0.18)])
        s.softness = rng.uniform(0.0, 0.02)
        s.glow, s.glow_gain = rng.uniform(0.02, 0.08), rng.uniform(0.0, 0.25)
    elif s.tech == "led":
        s.fg = LED_COLORS[rng.choice(P["led_hue"])]
        s.fg = tuple(int(np.clip(c * rng.uniform(0.9, 1.0), 0, 255)) for c in s.fg)
        s.bg = tuple(int(rng.uniform(0, 26) * (0.4 + c / 255)) for c in s.fg)
        s.ghost = rng.choice([0.0, rng.uniform(0.02, 0.08), rng.uniform(0.05, 0.16)])
        s.glow, s.glow_gain = rng.uniform(0.03, 0.22), rng.uniform(0.2, 1.1)
        s.white_core = rng.choice([0.0, rng.uniform(0.2, 0.8)])
        s.softness = rng.uniform(0.0, 0.02)
    else:  # vfd
        s.fg = (int(rng.uniform(90, 170)), int(rng.uniform(225, 255)), int(rng.uniform(190, 245)))
        s.bg = (rng.randint(0, 14), rng.randint(4, 22), rng.randint(6, 26))
        s.ghost = rng.choice([0.02, rng.uniform(0.04, 0.14)])
        s.glow, s.glow_gain = rng.uniform(0.04, 0.2), rng.uniform(0.4, 1.0)
        s.white_core = rng.uniform(0.0, 0.4)
        s.mesh = rng.uniform(0.15, 0.5)
        s.mesh_period = max(2.0, s.h / rng.uniform(14, 34))
        s.softness = rng.uniform(0.0, 0.02)
    files = dseg_files(split)
    if files and rng.random() < 0.3:  # evaluation sets only: a licensed segment font stands in for the polygon renderer (data/fonts_seg7.yaml)
        s.dsegfont = rng.choice(files)
        s.kind = "14" if "DSEG14" in s.dsegfont else "7"
        s.dp_slot = s.colon = True
    return s


DP_PALETTES = {
    # light-blue-on-white and other pale or tinted glass; the held-out lines use tints the training lines never draw
    "train": [((236, 242, 250), (70, 110, 200)), ((226, 232, 238), (80, 100, 150)), ((232, 238, 226), (90, 130, 90)), ((244, 240, 226), (140, 110, 60))],
    "held": [((238, 232, 246), (120, 90, 190)), ((226, 240, 240), (60, 130, 140)), ((246, 236, 232), (170, 90, 80))],
}


def apply_dp_style(s: Style, rng: random.Random, mode: str = "train") -> Style:
    """Makes the decimal point hard to see, drawing from per-mode bands: small, faint, blurred, shifted off the baseline, pale or tinted glass, and a
    visible ghost dp (an unlit dp is a distractor). `held` uses bands and palettes `train` never draws and is for evaluation only. Only a style from the
    `train` pocket goes in here: the dev and sealed style pockets are not touched."""
    held = mode == "held"
    s.dp_slot = True
    s.dp = rng.choice(["sq", "round"])
    if held:
        s.dp_size = rng.uniform(0.75, 0.95)
        s.dp_gain = rng.uniform(0.5, 0.65)
        s.dp_blur = rng.uniform(0.028, 0.04)
        s.dp_dy = rng.uniform(0.1, 0.45) * rng.choice([-1, 1]) * 1.4
        s.dp_dx = rng.uniform(-0.25, 0.25)
    else:
        s.dp_size = rng.choice([rng.uniform(0.45, 0.72), rng.uniform(0.98, 1.6)])
        s.dp_gain = rng.choice([rng.uniform(0.25, 0.48), rng.uniform(0.7, 1.0)])
        s.dp_blur = rng.choice([0.0, rng.uniform(0.0, 0.025)])
        s.dp_dy = rng.uniform(-0.55, 0.3)
        s.dp_dx = rng.uniform(-0.35, 0.35)
    if s.tech == "lcd" and rng.random() < (0.5 if held else 0.3):
        bg, ink = rng.choice(DP_PALETTES[mode])
        s.bg = tuple(int(np.clip(c + rng.uniform(-6, 6), 0, 255)) for c in bg)
        f = rng.uniform(0.35, 0.8)
        s.fg = tuple(int(b * (1 - f) + c * f) for b, c in zip(s.bg, ink, strict=True))
    if s.tech in ("lcd", "lcdneg") and rng.random() < 0.5:
        s.ghost = max(s.ghost, rng.uniform(0.1, 0.22))
        s.dp_ghost = rng.uniform(1.0, 2.2)
    s.dp_gain = max(s.dp_gain, min(1.0, s.ghost * s.dp_ghost * 1.8 + 0.05))  # a lit dp stays clearly above an unlit one
    s.dp_size = max(s.dp_size, 1.6 / max(1.0, s.t * s.h))  # at least about 1.6 px across at render scale: smaller is no longer ink
    return s


def apply_ep_style(s: Style, rng: random.Random, mode: str, kind: str, palette: bool = True) -> Style:
    """Styles for big readouts: digit cells much wider than the segments, so a 1 sits at the right edge of a long empty cell; a big baseline point or,
    in dates, a point at half height between digit pairs (not a colon: one dot); colons of varying size in times; pale or tinted glass. `held` goes
    beyond the training bands (wider cells, bigger points) and is for evaluation only."""
    held = mode == "held"
    s.dp_slot = True
    s.colon = True
    s.wr = rng.uniform(0.86, 0.95) if held else rng.uniform(0.5, 0.85)
    s.spacing = rng.uniform(1.1, 1.4) if held else (rng.uniform(0.08, 0.4) if rng.random() < 0.45 else rng.uniform(0.4, 1.1))
    s.dp = rng.choice(["sq", "round"])
    s.dp_size = rng.uniform(2.2, 2.8) if held else rng.uniform(1.0, 2.0)
    s.dp_gain = rng.uniform(0.7, 1.0)
    s.dp_blur = rng.choice([0.0, rng.uniform(0.0, 0.02)])
    s.dp_dx = rng.uniform(-0.3, 0.3)
    if kind == "date" and rng.random() < 0.45:
        f = rng.uniform(0.25, 0.55)  # point centre height as a share of the digit height
        s.dp_dy = -(f - s.dp_size * s.t / 2) / s.t
    else:
        s.dp_dy = rng.uniform(-0.3, 0.3)
    s.colon_size = rng.uniform(0.5, 1.2)
    if kind == "time":  # a clock face has no points after its digits, and its colon sits in a narrow gap
        s.colon_tight = rng.choice([1.0, rng.uniform(0.1, 0.5), rng.uniform(0.1, 0.5)])
        s.dp_slot = rng.random() < 0.3
    s.colon_gap = rng.uniform(0.7, 1.6)
    if palette and s.tech == "lcd" and rng.random() < 0.6:
        bg, ink = rng.choice(DP_PALETTES["held" if held else "train"])
        s.bg = tuple(int(np.clip(c + rng.uniform(-6, 6), 0, 255)) for c in bg)
        f = rng.uniform(0.5, 0.9)
        s.fg = tuple(int(b * (1 - f) + c * f) for b, c in zip(s.bg, ink, strict=True))
        s.ghost = rng.choice([0.0, rng.uniform(0.05, 0.2)])
    s.dp_gain = max(s.dp_gain, min(1.0, s.ghost * s.dp_ghost * 1.8 + 0.05))
    s.dp_size = max(s.dp_size, 1.6 / max(1.0, s.t * s.h))
    return s


def dseg_files(split: str) -> list[str]:
    """DSEG font files for a split: the dev sets use the Classic families, the sealed sets the Modern ones; training never uses any."""
    root = os.environ.get("ONEOCR_FONT_ROOT")
    fam = {"dev": ("DSEG7-Classic", "DSEG14-Classic"), "sealed": ("DSEG7-Modern", "DSEG14-Modern")}.get(split)
    if not root or not fam:
        return []
    out: list[str] = []
    for f in fam:
        out += [str(p) for p in sorted((Path(root) / "dseg" / f).glob("*.ttf")) if any(k in p.name for k in ("-Regular", "-Italic", "-Bold."))]
    return out


# ---------------------------------------------------------------------------------------------------- geometry
def _round_rect(x0, y0, x1, y1, r, n=5):
    r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _chamfer(x0, y0, x1, y1, c):
    c = min(c, (x1 - x0) / 2, (y1 - y0) / 2)
    return [(x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1 - c), (x1 - c, y1), (x0 + c, y1), (x0, y1 - c), (x0, y0 + c)]


def _oval(x0, y0, x1, y1, n=16):
    cx, cy, a, b = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    return [(cx + a * math.cos(2 * math.pi * k / n), cy + b * math.sin(2 * math.pi * k / n)) for k in range(n)]


def segment_polys(st: Style, w: float, h: float) -> dict[str, list[tuple[float, float]]]:
    """Polygons of every segment of one cell, in cell coordinates (x right, y down, before slant)."""
    t, gp = st.t * h, st.gap * h
    ym = h / 2
    shape = st.shape
    polys: dict[str, list] = {}

    def hexseg(p0, p1, k=1.0):
        (x0, y0), (x1, y1) = p0, p1
        L = math.hypot(x1 - x0, y1 - y0)
        dx, dy = (x1 - x0) / L, (y1 - y0) / L
        nx, ny = -dy, dx
        s = gp * 0.71  # neighbours meet on a 45-degree line; this pull leaves a gap of gp across it
        ax, ay, bx, by = x0 + dx * s, y0 + dy * s, x1 - dx * s, y1 - dy * s
        hb = t / 2 * k
        return [(ax, ay), (ax + dx * hb + nx * t / 2, ay + dy * hb + ny * t / 2), (bx - dx * hb + nx * t / 2, by - dy * hb + ny * t / 2), (bx, by),
                (bx - dx * hb - nx * t / 2, by - dy * hb - ny * t / 2), (ax + dx * hb - nx * t / 2, ay + dy * hb - ny * t / 2)]  # fmt: skip

    if shape in ("hex", "pointy"):
        k = st.tip if shape == "pointy" else 1.0
        xl, xr, yt, yb = t / 2, w - t / 2, t / 2, h - t / 2
        for name, p0, p1 in (("a", (xl, yt), (xr, yt)), ("d", (xl, yb), (xr, yb)), ("g", (xl, ym), (xr, ym)), ("b", (xr, yt), (xr, ym)),
                             ("c", (xr, ym), (xr, yb)), ("f", (xl, yt), (xl, ym)), ("e", (xl, ym), (xl, yb))):  # fmt: skip
            polys[name] = hexseg(p0, p1, k)
        polys["m"] = hexseg((w / 2 + gp * 0.2, ym), (xr, ym), k)
        polys["g"] = hexseg((xl, ym), (w / 2 - gp * 0.2, ym), k) if st.kind == "14" else polys["g"]
    else:
        # bar geometry: horizontals span the width, verticals sit between them; shapes differ in how the bars end
        def bar(x0, y0, x1, y1):
            if shape == "round":
                return _round_rect(x0, y0, x1, y1, t / 2)
            if shape == "chamfer":
                return _chamfer(x0, y0, x1, y1, t * 0.4)
            if shape == "oval":
                return _oval(x0, y0, x1, y1)
            if shape == "tapered":  # wide at the outer end, narrow at the inner
                horizontal = (x1 - x0) > (y1 - y0)
                if horizontal:
                    return [(x0, y0), (x1, y0), (x1 - t * 0.2, y1), (x0 + t * 0.2, y1)] if y0 < h / 2 - 1e-6 else [(x0 + t * 0.2, y0), (x1 - t * 0.2, y0), (x1, y1), (x0, y1)]
                return [(x0, y0), (x1, y0 + t * 0.2), (x1, y1 - t * 0.2), (x0, y1)] if x0 < w / 2 else [(x0, y0 + t * 0.2), (x1, y0), (x1, y1), (x0, y1 - t * 0.2)]
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

        v0, v1 = t + gp, ym - gp / 2
        polys["a"] = bar(0, 0, w, t)
        polys["d"] = bar(0, h - t, w, h)
        polys["g"] = bar(t + gp, ym - t / 2, (w / 2 - gp / 2) if st.kind == "14" else (w - t - gp), ym + t / 2)
        polys["m"] = bar(w / 2 + gp / 2, ym - t / 2, w - t - gp, ym + t / 2)
        polys["f"] = bar(0, v0, t, v1)
        polys["e"] = bar(0, ym + gp / 2, t, h - t - gp)
        polys["b"] = bar(w - t, v0, w, v1)
        polys["c"] = bar(w - t, ym + gp / 2, w, h - t - gp)
    if st.kind == "14":
        cx, tt = w / 2, t * 0.85
        top, bot = t + gp, h - t - gp
        polys["i"] = [(cx - tt / 2, top), (cx + tt / 2, top), (cx + tt / 2, ym - t / 2 - gp), (cx - tt / 2, ym - t / 2 - gp)]
        polys["l"] = [(cx - tt / 2, ym + t / 2 + gp), (cx + tt / 2, ym + t / 2 + gp), (cx + tt / 2, bot), (cx - tt / 2, bot)]
        d = t * 0.45
        ix0, ix1 = t + gp * 1.2, cx - tt / 2 - gp
        polys["h"] = [(ix0, top), (ix0 + d * 1.8, top), (ix1, ym - t / 2 - gp - d * 1.0), (ix1, ym - t / 2 - gp), (ix1 - d * 1.8, ym - t / 2 - gp), (ix0, top + d * 1.8)]
        polys["j"] = [(w - ix0, top), (w - ix0 - d * 1.8, top), (w - ix1, ym - t / 2 - gp - d * 1.0), (w - ix1, ym - t / 2 - gp), (w - ix1 + d * 1.8, ym - t / 2 - gp), (w - ix0, top + d * 1.8)]
        polys["k"] = [(ix0, bot), (ix0 + d * 1.8, bot), (ix1, ym + t / 2 + gp + d * 1.0), (ix1, ym + t / 2 + gp), (ix1 - d * 1.8, ym + t / 2 + gp), (ix0, bot - d * 1.8)]
        polys["n"] = [(w - ix0, bot), (w - ix0 - d * 1.8, bot), (w - ix1, ym + t / 2 + gp + d * 1.0), (w - ix1, ym + t / 2 + gp), (w - ix1 + d * 1.8, ym + t / 2 + gp), (w - ix0, bot - d * 1.8)]
    return polys


@dataclass
class Cell:
    kind: str  # glyph | colon | ring
    ch: str = " "
    dp: bool = False
    x: float = 0.0
    w: float = 0.0


def build_cells(text: str, st: Style, pad_left: int = 0, pad_right: int = 0) -> list[Cell]:
    """Cells for a text: '.' belongs to the cell before it, ':' is its own narrow cell, other characters one cell each; blank cells pad both sides."""
    cells: list[Cell] = [Cell("glyph") for _ in range(pad_left)]
    for ch in text:
        if ch == "." and cells and cells[-1].kind == "glyph" and not cells[-1].dp:
            cells[-1].dp = True
        elif ch == ".":
            cells.append(Cell("glyph", " ", dp=True))
        elif ch == ":":
            cells.append(Cell("colon"))
        else:
            cells.append(Cell("glyph", ch))
    cells += [Cell("glyph") for _ in range(pad_right)]
    return cells


def layout(cells: list[Cell], st: Style) -> tuple[float, float]:
    """Sets x and w of every cell; returns the total width (before slant)."""
    w = st.wr * st.h
    t = st.t * st.h
    sp = st.spacing * w
    dpd = st.dp_size * t
    if st.dp_slot:
        sp = max(sp, dpd * 1.5)  # the decimal point sits in the space after the digit
    x = 0.0
    for c in cells:
        if c.kind == "colon":
            x -= sp * (1 - st.colon_tight)
        c.x = x
        if c.kind == "colon":
            c.w = max(dpd * 1.2 * st.colon_size, t) * st.colon_gap
            x += c.w + sp * 0.6 * st.colon_tight
        else:
            c.w = w
            x += w + sp
    return x - sp, w


def _poly_shear(poly, slant_tan, h, x_off, y_off):
    return [(x + x_off + (h - y) * slant_tan, y + y_off) for x, y in poly]


def draw_display(text: str, st: Style, rng: random.Random, pad_left: int = 0, pad_right: int = 0, margin: float = 0.5, ss: int = 3,
                 ghost_colon: bool = False) -> dict:  # fmt: skip
    """Renders the display as float RGB [H, W, 3] (0..255) with its truth geometry.

    Returns {image, lit (bool ink mask at final scale), box (x0, y0, x1, y1 of the lit text's cell-height box), cells, text}.
    """
    h = st.h
    cells = build_cells(text, st, pad_left, pad_right)
    total, w = layout(cells, st)
    tan = math.tan(math.radians(st.slant))
    mx, my = margin * h, margin * h * 0.8
    W = int(math.ceil(total + h * tan + 2 * mx + 2))
    H = int(math.ceil(h + 2 * my + 2))
    x0, y0 = mx, my
    segs = SEG7 if st.kind == "7" else SEG14
    polys = segment_polys(st, w, h)
    t = st.t * h
    dpd = st.dp_size * t

    lit = Image.new("L", (W * ss, H * ss), 0)
    ghost = Image.new("L", (W * ss, H * ss), 0)
    dpl_img, dpg_img = Image.new("L", (W * ss, H * ss), 0), Image.new("L", (W * ss, H * ss), 0)
    dl, dg = ImageDraw.Draw(lit), ImageDraw.Draw(ghost)
    ddl, ddg = ImageDraw.Draw(dpl_img), ImageDraw.Draw(dpg_img)

    def sc(poly):
        return [(x * ss, y * ss) for x, y in poly]

    def dot(draw, cx, cy, k=1.0):
        # a point of the dot lies on the slanted baseline of its cell
        r = dpd / 2 * k
        px = cx + (h - cy) * tan
        if st.dp == "round":
            draw.ellipse(sc([(px - r, cy - r), (px + r, cy + r)]), fill=255)
        else:
            draw.polygon(sc([(px - r, cy - r), (px + r, cy - r), (px + r, cy + r), (px - r, cy + r)]), fill=255)

    for c in cells:
        if c.kind == "colon":
            cx = x0 + c.x + c.w / 2
            for fy in (0.32, 0.68):
                cy = y0 + h * fy
                dot(dl, cx, cy, st.colon_size)
            continue
        names = segs.get(c.ch, "") if c.ch in segs else ""
        allnames = ALL7 if st.kind == "7" else ALL14
        if True:
            for name in allnames:
                p = polys.get("m" if (name == "m") else name)
                if p is None:
                    continue
                if name == "g" and st.kind == "7":
                    p = polys["g"]
                poly = sc(_poly_shear(p, tan, h, x0 + c.x, y0))
                dg.polygon(poly, fill=255)
                if name in names:
                    dl.polygon(poly, fill=255)
        if st.dp_slot or c.dp:
            cx = x0 + c.x + w + max(st.spacing * w, dpd * 1.5) / 2 + st.dp_dx * dpd
            cy = y0 + h - dpd / 2 + st.dp_dy * t
            dot(ddg, cx, cy)
            if c.dp:
                dot(ddl, cx, cy)
    for c in cells:
        if c.kind == "colon" and ghost_colon is not None:
            cx = x0 + c.x + c.w / 2
            for fy in (0.32, 0.68):
                dot(dg, cx, y0 + h * fy, st.colon_size)

    lit_f = np.asarray(lit.resize((W, H), Image.BOX), dtype=np.float32) / 255.0
    ghost_f = np.asarray(ghost.resize((W, H), Image.BOX), dtype=np.float32) / 255.0
    dpl_f = np.asarray(dpl_img.resize((W, H), Image.BOX), dtype=np.float32) / 255.0
    dpg_f = np.asarray(dpg_img.resize((W, H), Image.BOX), dtype=np.float32) / 255.0
    # the segments' masks (with the colon) and the cell dps' masks are kept apart so compose can give the dp its own strength; `lit` is their union
    return {"lit": np.maximum(lit_f, dpl_f), "ghost": np.maximum(ghost_f, dpg_f), "lit_main": lit_f, "ghost_main": ghost_f, "dp_lit": dpl_f, "dp_ghost": dpg_f,
            "cells": cells, "x0": x0, "y0": y0, "h": h, "w": w, "shape": (H, W), "total": total, "tan": tan}


def draw_display_font(text: str, st: Style, rng: random.Random, pad_left: int = 0, pad_right: int = 0, margin: float = 0.5, ss: int = 2) -> dict:
    """The same masks as `draw_display`, from a DSEG font: lit = the text, ghost = the same line with every glyph an 8 (unlit segments)."""
    from PIL import ImageFont

    probe = ImageFont.truetype(st.dsegfont, 100)
    bb = probe.getbbox("8")
    size = max(8, round(100 * st.h * ss / (bb[3] - bb[1])))
    font = ImageFont.truetype(st.dsegfont, size)
    full = " " * pad_left + text + " " * pad_right
    ghost_txt = "".join(c if c in ".:" else "8" for c in full)
    tw = font.getlength(ghost_txt) / ss
    mx, my = margin * st.h, margin * st.h * 0.8
    W, H = int(math.ceil(tw + 2 * mx + 2)), int(math.ceil(st.h + 2 * my + 2))
    y_base = (my + st.h) * ss
    lit, ghost = Image.new("L", (W * ss, H * ss), 0), Image.new("L", (W * ss, H * ss), 0)
    ImageDraw.Draw(ghost).text((mx * ss, y_base), ghost_txt, font=font, fill=255, anchor="ls")
    ImageDraw.Draw(lit).text((mx * ss, y_base), full, font=font, fill=255, anchor="ls")
    lit_f = np.asarray(lit.resize((W, H), Image.BOX), dtype=np.float32) / 255.0
    ghost_f = np.asarray(ghost.resize((W, H), Image.BOX), dtype=np.float32) / 255.0
    return {"lit": lit_f, "ghost": ghost_f, "cells": [], "x0": mx, "y0": my, "h": st.h, "w": st.wr * st.h, "shape": (H, W), "total": tw, "tan": 0.0}


def compose(d: dict, st: Style, rng: random.Random) -> dict:
    """Turns the lit and ghost masks into the appearance of the display technology; returns RGB float [H, W, 3] and the line box."""
    H, W = d["shape"]
    lit, ghost = d["lit"], d["ghost"]
    if "dp_lit" in d and (st.dp_gain != 1.0 or st.dp_ghost != 1.0 or st.dp_blur > 0):
        dpl = gaussian_filter(d["dp_lit"], st.dp_blur * st.h) if st.dp_blur > 0 else d["dp_lit"]
        dpg = gaussian_filter(d["dp_ghost"], st.dp_blur * st.h) if st.dp_blur > 0 else d["dp_ghost"]
        lit = np.maximum(d["lit_main"], dpl * st.dp_gain)
        ghost = np.maximum(d["ghost_main"], np.clip(dpg * st.dp_ghost, 0, 1))
    bg = np.array(st.bg, dtype=np.float32)
    fg = np.array(st.fg, dtype=np.float32)
    h = st.h
    if st.softness > 0:
        lit = gaussian_filter(lit, st.softness * h)
        ghost = gaussian_filter(ghost, st.softness * h)
    img = np.broadcast_to(bg, (H, W, 3)).copy()
    if st.tech in ("lcd",):
        if st.shadow[2] > 0:
            dx, dy = int(round(st.shadow[0] * st.t * h)), int(round(st.shadow[1] * st.t * h))
            sh = np.roll(np.roll(lit, dy, axis=0), dx, axis=1)
            img = img * (1 - sh[..., None] * st.shadow[2] * 0.8)  # a soft darker offset copy under the segments
        img = img * (1 - ghost[..., None] * st.ghost) + fg * ghost[..., None] * st.ghost
        img = img * (1 - lit[..., None]) + fg * lit[..., None]
    else:
        gcol = fg * st.ghost
        img = img + ghost[..., None] * gcol * (1 - lit[..., None])
        core = fg * (1 - st.white_core) + 255.0 * st.white_core
        img = img * (1 - lit[..., None]) + core * lit[..., None]
        if st.glow_gain > 0:
            glow = gaussian_filter(lit, st.glow * h + 0.5)
            img = img + glow[..., None] * fg * st.glow_gain
            wide = gaussian_filter(lit, st.glow * h * 3.5 + 1.0)
            img = img + wide[..., None] * fg * st.glow_gain * 0.35
        if st.tech == "vfd" and st.mesh > 0:
            yy, xx = np.mgrid[0:H, 0:W]
            p = st.mesh_period
            mesh = 0.5 + 0.5 * np.cos(2 * np.pi * xx / p) * np.cos(2 * np.pi * yy / p)
            img = img * (1 - st.mesh * (1 - mesh)[..., None] * 0.7)
    img = np.clip(img, 0, 255)
    cols = np.nonzero(d["lit"].max(axis=0) > 0.25)[0]
    x_a, x_b = (float(cols[0]), float(cols[-1] + 1)) if len(cols) else (d["x0"], d["x0"] + d["w"])
    box = (max(0.0, x_a), d["y0"], min(float(W), x_b), d["y0"] + d["h"])
    return {"image": img.astype(np.float32), "box": box}
