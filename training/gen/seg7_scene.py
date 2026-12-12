"""Photo-realistic scenes of devices with segment displays, with exact truth.

A scene is a device (a case with a bezel, a recessed glass window, buttons, printed legends) photographed on a procedural background. The
window shows one to four readouts drawn by the polygon renderer (gen/seg7_render.py) and printed text beside them (units, names, dates).
Everything the picture shows as text is a truth line with a quad; what is not text (icons, battery marks) is an ignore box; the glass
window is the `display` region. Nothing is read from an image: the truth is the generator's own inputs carried through the same
homography as the pixels.

Optics, each switched on with its own probability by the severity of the shot (clean | light | photo | heavy):
  parallax shadow of the bezel falling on the glass, polariser shading and viewing-angle contrast loss (LCD), backlight bleed at the glass
  edges, specular streaks and spot highlights on the cover glass, bloom around lit LED/VFD segments, rolling-shutter banding on emissive
  displays, a bevelled case with a drop shadow, then the camera chain of gen/seg7_photo.py (perspective, blur, noise, JPEG, quarter turns).

Print fonts for the legends come from the licence-checked pool of data/fonts.yaml: families of the `train` split for training scenes, of the
`heldout` split for the dev and tune cuts. Public entry point: `make_scene`.
"""

from __future__ import annotations

import functools
import math
import os
import random
from pathlib import Path

import numpy as np
import yaml
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from gen import seg7 as s7
from gen import seg7_photo as ph
from gen.seg7_render import Style, apply_ep_style, compose, sample_style

DATA = Path(__file__).resolve().parent.parent / "data"

CATEGORIES = ("lcd-clean", "led-clean", "lcd-photo", "led-photo", "labels", "clock", "bigpale", "turned", "multi")
# the share of each category in a training mix
TRAIN_MIX = {"lcd-clean": 0.08, "led-clean": 0.06, "lcd-photo": 0.2, "led-photo": 0.14, "labels": 0.2, "clock": 0.1, "bigpale": 0.1, "turned": 0.04, "multi": 0.08}

UNITS = ["°C", "°F", "kg", "lb", "V", "A", "Hz", "RPM", "kWh", "%", "mmHg", "/min", "mg/dL", "mmol/L", "BPM", "%RH", "W", "L", "km/h", "ml", "g", "min", "sec", "kPa", "bar"]
WORDS = ["SYS", "DIA", "PULSE", "Temp", "TIME", "SET", "TARE", "AUTO", "HOLD", "MAX", "MIN", "AM", "PM", "Date:", "Time:", "SpO2", "PR", "HR", "Total", "Humidity",
         "Weight", "Power", "Net", "Gross", "OUT", "IN", "MODE", "START", "STOP", "ZERO", "Battery", "Menu", "OK", "ENTER", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]  # fmt: skip
WORDS_HELD = ["Humid", "Energy", "Volt", "Amps", "Glucose", "Oven", "Timer", "Alarm", "Weigh", "Cal", "Press", "Flow", "Level", "Today", "Sleep", "Result", "Tank", "Meter"]
BUTTONS = ["SET", "MODE", "START", "STOP", "ON/OFF", "MENU", "OK", "UNIT", "ZERO", "TARE", "MEM", "+", "-", "<", ">", "UP", "DOWN", "LIGHT", "RESET", "CLEAR", "SEL"]
COMBO_EN = ["Mother's Day", "Total", "Reading"]  # captions of device photos placed in documents live in pages/devices.py


# ----------------------------------------------------------------------------------------------------------------------------- fonts
@functools.lru_cache(maxsize=None)
def _cmap(path: str) -> frozenset:
    return frozenset(TTFont(path, lazy=True).getBestCmap().keys())


@functools.lru_cache(maxsize=None)
def label_font_files(split: str) -> tuple[str, ...]:
    """Upright print fonts of the licence-checked pool: the `train` split for training scenes, `heldout` for the dev and tune cuts."""
    root = os.environ.get("ONEOCR_FONT_ROOT", "fonts-cache")
    from pages.fontpool import family_roles

    roles = family_roles()
    want = "train" if split == "train" else "heldout"
    out = []
    for e in yaml.safe_load((DATA / "fonts.yaml").read_text(encoding="utf-8"))["fonts"]:
        f = e["file"]
        if e["split"] != want or "Italic" in f or (want == "train" and roles.get(e["family"], "sans") not in ("sans", "mono")):  # the held-out pool is small and not role-tagged
            continue
        p = Path(root) / f
        if p.exists() and all(ord(c) in _cmap(str(p)) for c in "°C%/:.-0123456789AMPabcdeghiklmnoprstuwxy"):
            out.append(str(p))
    return tuple(sorted(out))


@functools.lru_cache(maxsize=512)
def _font(path: str, size: int):
    return ImageFont.truetype(path, size)


def pick_font(rng: random.Random, split: str, size: float):
    files = label_font_files(split)
    if not files:  # a wrong font root must not silently give every legend the same default face
        raise RuntimeError(f"no print fonts for split {split!r} under ONEOCR_FONT_ROOT={os.environ.get('ONEOCR_FONT_ROOT')}")
    return _font(files[rng.randrange(len(files))], max(8, int(round(size))))


# ----------------------------------------------------------------------------------------------------------------------------- helpers
def _digits(rng: random.Random, n: int, lead: bool = True) -> str:
    s = "".join(rng.choice("0123456789") for _ in range(n))
    return (str(rng.randint(1, 9)) + s[1:]) if lead and n > 1 else s


def _mix(a, b, k):
    return tuple(int(x * (1 - k) + y * k) for x, y in zip(a, b))


def _quad(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _ink(st: Style) -> tuple:
    """Colour printed legends take on the glass: the segment ink, softened."""
    return _mix(st.fg, st.bg, 0.12) if st.tech in ("lcd", "lcdneg") else _mix(st.fg, st.bg, 0.25)


def _legend(rng: random.Random, split: str, kind: str) -> str:
    if kind == "unit":
        return rng.choice(UNITS)
    pool = WORDS + (WORDS_HELD if split != "train" else [])
    return rng.choice(pool)


# ----------------------------------------------------------------------------------------------------------------------------- rows
def plan_rows(layout: str, rng: random.Random, split: str, st0: Style, base_h: float) -> list[dict]:
    """Rows of the window: text, height factor, legends before and after. Texts use only characters the style can show."""
    text_split = "train" if split == "train" else "dev"
    rows: list[dict] = []

    def row(text, hf=1.0, pre=None, suf=None, suf_pos="top", ep=None):
        rows.append(dict(text=text, hf=hf, pre=pre, suf=suf, suf_pos=suf_pos, ep=ep))

    if layout == "bp":
        row(str(rng.randint(85, 199)), 1.0, "SYS", "mmHg")
        row(str(rng.randint(45, 119)), 0.9, "DIA", "mmHg")
        row(str(rng.randint(40, 130)), 0.75, "PULSE", "/min")
    elif layout == "thermo":
        row(f"{rng.randint(-9, 39)}.{rng.randint(0, 9)}", 1.0, None, rng.choice(["°C", "°F"]), "top")
        row(str(rng.randint(15, 95)), 0.55, None, "%RH", "bottom")
    elif layout == "scale":
        row(f"{rng.randint(0, 199)}.{rng.randint(0, 9)}" if rng.random() < 0.8 else f"{rng.randint(1, 9)}.{rng.randint(0, 99):02d}", 1.0, None, rng.choice(["kg", "lb", "g"]), "bottom")
    elif layout == "meter":
        row(_digits(rng, rng.randint(4, 7)) + rng.choice(["", "", f".{rng.randint(0, 9)}"]), 1.0, None, rng.choice(["kWh", "m3", "L", "kPa"]), "bottom")
        if rng.random() < 0.4:
            row(_digits(rng, rng.randint(2, 4)), 0.5, "Total", rng.choice(["V", "A", "W"]), "bottom")
    elif layout == "spo2":
        row(str(rng.randint(80, 100)), 1.0, "SpO2", "%")
        row(str(rng.randint(40, 140)), 0.8, "PR", rng.choice(["BPM", "/min"]))
    elif layout == "clock":
        t = f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}"
        if rng.random() < 0.35:
            t += f":{rng.randint(0, 59):02d}"
        row(t, 1.0, rng.choice([None, None, "Time:"]), rng.choice([None, "AM", "PM"]), "top")
        d = rng.choice([f"{rng.randint(1, 12)}.{rng.randint(1, 31):02d}", f"{rng.randint(1, 31)}-{rng.randint(1, 12)}", f"{rng.randint(1, 12):02d}-{rng.randint(1, 31):02d}",
                        f"{rng.randint(20, 29)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"])  # fmt: skip
        row(d, 0.5, rng.choice([None, "Date:", "Today"]) if rng.random() < 0.6 else None, rng.choice([None, rng.choice(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])]))
    elif layout == "big":
        t, kind = s7.ep_text(rng, st0)
        row(t, 1.0, None, rng.choice([None, None, "kg", "°C", "kWh"]), "bottom", ep=kind)
        if rng.random() < 0.3:
            t2, k2 = s7.ep_text(rng, st0)
            row(t2, 0.6, None, None, ep=k2)
    elif layout == "multi":
        for _ in range(rng.choice([3, 4])):
            row(s7.sample_text(rng, st0, text_split), rng.uniform(0.55, 1.0), rng.choice([None, _legend(rng, split, "word")]), rng.choice([None, _legend(rng, split, "unit")]))
    else:  # generic
        for r in range(rng.choice([1, 1, 2, 3])):
            row(s7.sample_text(rng, st0, text_split), 1.0 if r == 0 else rng.uniform(0.4, 0.75),
                _legend(rng, split, "word") if rng.random() < 0.2 else None, _legend(rng, split, "unit") if rng.random() < 0.35 else None,
                rng.choice(["top", "bottom"]))  # fmt: skip
    return rows


LAYOUTS_BY_CATEGORY = {
    "lcd-clean": ["generic"], "led-clean": ["generic"], "lcd-photo": ["generic", "generic", "thermo", "scale"], "led-photo": ["generic", "generic", "clock", "meter"],
    "labels": ["bp", "thermo", "scale", "meter", "spo2", "clock", "generic"], "clock": ["clock"], "bigpale": ["big"], "turned": ["generic", "bp", "thermo", "clock", "scale"],
    "multi": ["multi", "bp"],
}  # fmt: skip


# ----------------------------------------------------------------------------------------------------------------------------- optics
def _edge_dist(h: int, w: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return yy, xx, h - 1 - yy, w - 1 - xx


def glass(win: np.ndarray, st: Style, rng: random.Random, nrng: np.random.Generator, sev: str, base_h: float, par: dict) -> np.ndarray:
    """Cover-glass and panel effects on the window image (float RGB), before it is set into the case."""
    if sev == "clean" and rng.random() > 0.35:
        return win
    h, w, _ = win.shape
    top, left, bot, right = _edge_dist(h, w)
    strong = {"clean": 0.3, "light": 0.6, "photo": 1.0, "heavy": 1.3}[sev]
    out = win.astype(np.float32).copy()
    # parallax shadow: the bezel stands proud of the glass, so a band under its top and left (or other) edge is shaded
    if rng.random() < 0.8:
        ts = base_h * rng.uniform(0.08, 0.35)
        field = np.exp(-top / ts) * rng.uniform(0.2, 0.55) * strong
        if rng.random() < 0.7:
            field = field + np.exp(-left / ts) * rng.uniform(0.15, 0.5) * strong
        if rng.random() < 0.3:
            field = field + np.exp(-bot / (ts * 0.6)) * rng.uniform(0.05, 0.2) * strong
        out *= (1 - np.clip(field, 0, 0.8))[..., None]
        par["parallax"] = round(float(ts), 1)
    # LCD: polariser shading and viewing-angle contrast loss: a gradient of contrast and brightness across the glass
    if st.tech in ("lcd", "lcdneg") and rng.random() < 0.55 * strong:
        a = rng.uniform(0, 2 * math.pi)
        u = ((np.mgrid[0:h, 0:w][1] / max(w, 1) - 0.5) * math.cos(a) + (np.mgrid[0:h, 0:w][0] / max(h, 1) - 0.5) * math.sin(a))
        k = 1 - rng.uniform(0.15, 0.5) * np.clip(u * 2 + 0.5, 0, 1)  # contrast multiplier
        m = np.array(st.bg, dtype=np.float32)
        out = m + (out - m) * k[..., None]
        out *= (1 - rng.uniform(0.0, 0.18) * np.clip(u * 2 + 0.5, 0, 1))[..., None]
        par["viewing_angle"] = round(float(1 - k.min()), 2)
    # backlight bleed: the light guide shows at the glass edges
    if rng.random() < 0.3 * strong and st.tech in ("lcd", "lcdneg", "led"):
        d = np.minimum(np.minimum(top, bot), np.minimum(left, right))
        bleed = np.exp(-d / (0.12 * min(h, w) + 1)) * rng.uniform(8, 55)
        tint = np.array(_mix((255, 255, 255), st.bg, rng.uniform(0.2, 0.7)), dtype=np.float32) / 255.0
        out += bleed[..., None] * tint
        par["bleed"] = True
    # emissive bloom: lit segments spill light over the glass
    if st.tech in ("led", "vfd") and rng.random() < 0.7 * strong:
        lum = out.max(axis=2)
        hot = np.clip((lum - 150) / 105.0, 0, 1)
        sig = max(1.0, base_h * rng.uniform(0.06, 0.25))
        bloom = np.stack([gaussian_filter(hot * out[..., c], sig) for c in range(3)], -1)
        out += bloom * rng.uniform(0.25, 0.9)
        par["bloom"] = round(float(sig), 1)
    # rolling shutter: bands where the shutter caught the multiplexed segments in different phases
    if st.tech in ("led", "vfd") and rng.random() < 0.45 * strong:
        per = h * rng.uniform(0.06, 0.45)
        amp = rng.uniform(0.15, 0.7)
        ph0 = rng.uniform(0, 2 * math.pi)
        tilt = rng.uniform(-0.05, 0.05)
        yy = np.mgrid[0:h, 0:w][0] + tilt * np.mgrid[0:h, 0:w][1]
        band = 1 - amp * (0.5 + 0.5 * np.sin(2 * math.pi * yy / per + ph0)) ** 2
        lit = np.clip((out.max(axis=2) - np.array(st.bg).max()) / 120.0, 0, 1)
        out = out * (1 - lit[..., None]) + out * band[..., None] * lit[..., None]
        par["rolling_shutter"] = [round(float(per), 1), round(float(amp), 2)]
    # specular streaks and spot highlights on the cover glass
    if rng.random() < 0.55 * strong:
        for _ in range(rng.choice([1, 1, 2])):
            a = rng.uniform(0.15, 1.45) * rng.choice([-1, 1])
            c = rng.uniform(-0.3, 1.3)
            wd = rng.uniform(0.02, 0.12)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            v = (xx / w) * math.cos(a) + (yy / h) * math.sin(a)
            streak = np.exp(-0.5 * ((v - c) / wd) ** 2) * rng.uniform(0.25, 0.9) * strong
            if rng.random() < 0.5:  # a second, fainter band beside it
                streak += np.exp(-0.5 * ((v - c - wd * 2.6) / (wd * 0.5)) ** 2) * 0.3 * strong
            taper = np.clip(1 - np.abs((xx / w - 0.5) * math.sin(a) - (yy / h - 0.5) * math.cos(a)) * rng.uniform(0.5, 1.6), 0.2, 1)
            out += (streak * taper * 255 * rng.uniform(0.35, 0.8))[..., None] * np.array([1.0, 0.99, 0.96], dtype=np.float32)
        par["glare_streak"] = True
    if rng.random() < 0.25 * strong:  # spot highlight (a lamp)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.06, 0.25) * max(h, w)
        out += (np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / r**2)) * rng.uniform(80, 220))[..., None]
        par["glare_spot"] = True
    return np.clip(out, 0, 255)


def procedural_background(W: int, H: int, nrng: np.random.Generator, rng: random.Random) -> np.ndarray:
    """A table, floor, cloth, tile or wall for the device to lie on; no photographs, no external textures."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    kind = rng.choice(["wood", "cloth", "tile", "concrete", "paper", "gradient", "dark"])
    base = nrng.uniform(50, 225, 3).astype(np.float32)
    if kind == "dark":
        base = nrng.uniform(8, 60, 3).astype(np.float32)
    a, g = rng.uniform(-0.5, 0.5), rng.uniform(0, 6.28)
    field = 1 + a * ((xx / W - 0.5) * math.cos(g) + (yy / H - 0.5) * math.sin(g))
    img = base[None, None, :] * field[..., None]
    if kind == "wood":
        warp = gaussian_filter(nrng.standard_normal((H, W)).astype(np.float32), 25) * 25
        rings = np.sin((yy + warp) / rng.uniform(2.5, 9) + gaussian_filter(nrng.standard_normal((H, W)).astype(np.float32), 3) * 1.5)
        img = img * (1 + 0.08 * rings)[..., None]
        img += gaussian_filter(nrng.standard_normal((H, W)).astype(np.float32), 1.0)[..., None] * 5
    elif kind == "cloth":
        wv = np.sin(xx / rng.uniform(1.5, 3)) * np.sin(yy / rng.uniform(1.5, 3))
        img = img * (1 + 0.07 * wv)[..., None] + nrng.standard_normal((H, W, 1)).astype(np.float32) * 5
    elif kind == "tile":
        sz = rng.uniform(0.12, 0.35) * min(W, H)
        gx = (np.abs((xx % sz) - sz / 2) > sz / 2 - 3) | (np.abs((yy % sz) - sz / 2) > sz / 2 - 3)
        img = np.where(gx[..., None], img * 0.55, img) + gaussian_filter(nrng.standard_normal((H, W)).astype(np.float32), 2)[..., None] * 4
    elif kind == "concrete":
        img = img + gaussian_filter(nrng.standard_normal((H, W)).astype(np.float32), rng.uniform(1, 3))[..., None] * 14 + gaussian_filter(nrng.standard_normal((H, W)).astype(np.float32), 20)[..., None] * 40
    elif kind == "paper":
        img = img * 0.4 + 190 + nrng.standard_normal((H, W, 1)).astype(np.float32) * 3
    else:
        img = img + gaussian_filter(nrng.standard_normal((H, W)).astype(np.float32), rng.uniform(4, 30))[..., None] * 18
    # a few soft clutter shapes (cables, other objects) so the detector does not learn "plain background"
    pim = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pim, "RGBA")
    for _ in range(rng.choice([0, 1, 2, 3])):
        col = tuple(int(c) for c in nrng.uniform(10, 240, 3)) + (rng.randint(60, 200),)
        x0, y0 = rng.uniform(0, W), rng.uniform(0, H)
        if rng.random() < 0.5:
            d.line([x0, y0, x0 + rng.uniform(-W, W) * 0.5, y0 + rng.uniform(-H, H) * 0.5], fill=col, width=rng.randint(2, max(3, W // 60)))
        else:
            d.ellipse([x0, y0, x0 + rng.uniform(0.05, 0.3) * W, y0 + rng.uniform(0.05, 0.3) * H], fill=col)
    out = np.asarray(pim, dtype=np.float32)
    return np.clip(gaussian_filter(out, (0.8, 0.8, 0)), 0, 255)


def case_shading(scene: np.ndarray, mask: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    """A bevelled case: light from one side catches the rounded edge, a soft drop shadow falls on the background."""
    m = gaussian_filter(mask.astype(np.float32), 3.0 + 4.0 * rng.random())
    gy, gx = np.gradient(m)
    ang = rng.uniform(0, 2 * math.pi)
    lit = -(gx * math.cos(ang) + gy * math.sin(ang)) * 30 * strength
    sh = np.roll(np.roll(gaussian_filter(mask.astype(np.float32), 10), int(rng.uniform(4, 16)), 0), int(rng.uniform(-10, 14)), 1)
    out = scene * (1 - 0.45 * strength * np.clip(sh - mask, 0, 1))[..., None]
    out = out + (lit * mask)[..., None] * 8
    # vertical sheen on the case
    H = scene.shape[0]
    sheen = 1 + rng.uniform(-0.1, 0.1) * (np.linspace(-1, 1, H)[:, None] * 1.0)
    return np.where(mask[..., None] > 0.5, out * sheen[..., None], out)


# ----------------------------------------------------------------------------------------------------------------------------- scene
def make_scene(seed: int, idx: int, split: str = "train", category: str | None = None, size: tuple[int, int] | None = None, turns: int | None = None,
               max_side: int = 1100) -> dict:
    """One device scene. `split` is train | dev | tune (style pockets, legend words and print fonts differ). `category` is one of CATEGORIES.
    Returns image (uint8 RGB), truth lines (readouts and printed text, quads in image pixels), ignore boxes, the glass window, severity, style tag."""
    rng, nrng = s7.rngs(seed, idx, split + "/scene")
    if category is None:
        category = rng.choices(list(TRAIN_MIX), list(TRAIN_MIX.values()))[0]
    layout = rng.choice(LAYOUTS_BY_CATEGORY[category])
    emissive_cat = category in ("led-clean", "led-photo")
    tech_group = "led" if emissive_cat or (category in ("clock", "bigpale", "multi", "labels", "turned") and rng.random() < 0.4) else "lcd"
    tech = rng.choice(["lcd", "lcd", "lcdneg"] if tech_group == "lcd" else ["led", "led", "vfd"])
    sev = {"lcd-clean": "clean", "led-clean": "clean"}.get(category) or rng.choices(["light", "photo", "heavy"], [0.15, 0.6, 0.25])[0]
    W = size[0] if size else rng.randint(560, 1000)
    H = size[1] if size else int(W * rng.uniform(0.62, 1.0))
    if layout == "big":
        H = size[1] if size else rng.randint(560, 1000)
        W = size[0] if size else int(H * rng.uniform(0.8, 1.5))
    nrows_hint = {"bp": 3, "multi": 3, "spo2": 2, "clock": 2, "thermo": 2}.get(layout, 1)
    base_h = W * rng.uniform(0.07, 0.17) / (1.0 + 0.35 * (nrows_hint - 1))
    if layout == "big":
        base_h = H * rng.uniform(0.12, 0.22)
    kind = rng.choices(["7", "14"], [0.88, 0.12])[0] if layout not in ("bp", "meter", "scale", "spo2", "thermo", "clock", "big") else "7"
    pocket = split if split in ("train", "dev", "tune") else "train"
    st0 = sample_style(rng, pocket, h=base_h, kind=kind, tech=tech)
    st0.dp_slot = st0.colon = True
    if layout == "big":
        apply_ep_style(st0, rng, "train", "dec", palette=True)
    plan = plan_rows(layout, rng, split, st0, base_h)
    par: dict = {"optics": {}}

    # --- readout rows
    built = []
    for r in plan:
        st = Style(**{**st0.__dict__})
        st.h = base_h * r["hf"]
        if r["ep"]:
            apply_ep_style(st, rng, "train", r["ep"], palette=False)
        text = r["text"]
        if st.kind == "14":
            text = text.upper()
        d = s7.draw(text, st, rng, pad_left=rng.choice([0, 0, 1]), pad_right=rng.choice([0, 0, 1]), margin=0.25)
        c = compose(d, st, rng)
        built.append((st, text, c, r))
    ink = _ink(st0)
    fsz = lambda st: st.h * rng.uniform(0.26, 0.42)  # noqa: E731

    # --- measure rows with their legends
    gap = base_h * rng.uniform(0.18, 0.5)
    pad = base_h * rng.uniform(0.3, 0.8)
    items = []
    for st, text, c, r in built:
        fp = pick_font(rng, split, fsz(st)) if (r["pre"] or r["suf"]) else None
        pw = fp.getlength(r["pre"]) + gap if r["pre"] else 0
        sw = fp.getlength(r["suf"]) + gap * 0.6 if r["suf"] else 0
        items.append((pw, c["image"].shape[1], sw, fp))
    row_w = [pw + iw + sw for pw, iw, sw, _ in items]
    win_w = int(max(row_w) + 2 * pad)
    win_h = int(sum(c["image"].shape[0] for _, _, c, _ in built) + base_h * 0.25 * (len(built) - 1) + pad * 1.1)
    win = np.broadcast_to(np.array(st0.bg, dtype=np.float32), (win_h, win_w, 3)).copy()
    wim_draw: list[tuple] = []  # (kind, ...) drawn with PIL after the rows are pasted
    lines, ignore = [], []
    y = pad * 0.55
    align = rng.choice(["right", "left", "center", "spread"])
    for (st, text, c, r), (pw, iw, sw, fp) in zip(built, items):
        im = c["image"]
        ph_, pw_ = im.shape[:2]
        if align == "right":
            x = win_w - pad - iw - sw
        elif align == "left":
            x = pad + pw
        elif align == "center":
            x = (win_w - iw) / 2
        else:
            x = pad + pw
        x, yi = int(max(pad * 0.3 + pw, min(x, win_w - pad * 0.3 - iw - sw))), int(y)
        hh, ww = min(ph_, win_h - yi), min(pw_, win_w - x)
        if hh > 0 and ww > 0:
            win[yi : yi + hh, x : x + ww] = im[:hh, :ww]
        bx0, by0, bx1, by1 = c["box"]
        lines.append({"text": text, "quad": _quad(x + bx0, yi + by0, x + bx1, yi + by1), "role": "readout", "kind": st.kind, "tech": st.tech, "h": round(st.h, 1)})
        base_y = yi + by1  # digit baseline
        if r["pre"]:
            wim_draw.append(("text", r["pre"], fp, x + bx0 - gap * 0.7, yi + (by0 + by1) / 2 + fp.size * 0.35, "rs", "label"))
        if r["suf"]:
            ypos = base_y if r["suf_pos"] == "bottom" else yi + by0 + fp.size * 1.0
            wim_draw.append(("text", r["suf"], fp, x + bx1 + gap * 0.5, ypos, "ls", "unit"))
        y += ph_ + base_h * 0.25
    # icons on the glass (no truth text)
    pil_win = Image.fromarray(np.clip(win, 0, 255).astype(np.uint8))
    wd = ImageDraw.Draw(pil_win)
    col = tuple(int(v) for v in ink)
    for _ in range(rng.choice([0, 0, 1, 1, 2, 3])):
        s = base_h * rng.uniform(0.16, 0.34)
        ix, iy = rng.uniform(2, max(3, win_w - s * 3)), rng.choice([rng.uniform(1, pad * 0.5), rng.uniform(max(2, win_h - s * 1.5), max(3, win_h - 2))])
        s7.draw_icon(wd, ix, iy, s, col, rng)
        ignore.append([ix - 1, iy - 1, ix + s * 1.35, iy + s * 1.05])
    for item in wim_draw:
        _, text, fnt, x, yb, anc, role = item
        wd.text((x, yb), text, font=fnt, fill=col, anchor=anc)
        bb = wd.textbbox((x, yb), text, font=fnt, anchor=anc)
        lines.append({"text": text, "quad": _quad(*bb), "role": role, "kind": "print", "tech": "print", "h": round(float(fnt.size), 1)})
    win = np.asarray(pil_win, dtype=np.float32)
    win_lines = len(lines)
    win = glass(win, st0, rng, nrng, sev, base_h, par["optics"])

    # --- the case and the scene
    bw = int(win_w * rng.uniform(1.12, 1.7))
    bh = int(win_h * rng.uniform(1.5, 2.8))
    W = max(W, int(bw / rng.uniform(0.62, 0.92)))  # the case sets the picture's size: a wide readout makes a wide picture
    H = max(H, int(bh / rng.uniform(0.62, 0.92)))
    if layout == "big":
        bw, bh = int(min(W * 0.96, max(win_w * 1.15, W * rng.uniform(0.6, 0.96)))), int(min(H * 0.96, max(win_h * 1.4, H * rng.uniform(0.6, 0.96))))
    bx, by = rng.randint(0, max(0, W - bw)), rng.randint(0, max(0, H - bh))
    scene = procedural_background(W, H, nrng, rng)
    body_col = tuple(int(v) for v in (nrng.uniform(10, 235, 3) if rng.random() < 0.7 else np.array([rng.randint(0, 45)] * 3)))
    sim = Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8))
    sd = ImageDraw.Draw(sim)
    rad = int(min(bw, bh) * rng.uniform(0.02, 0.1))
    sd.rounded_rectangle([bx, by, bx + bw, by + bh], radius=rad, fill=body_col)
    wx = bx + (bw - win_w) // 2 + int(rng.uniform(-0.1, 0.1) * (bw - win_w))
    wy = by + int((bh - win_h) * rng.uniform(0.06, 0.4))
    bez = max(2, int(base_h * rng.uniform(0.08, 0.28)))
    bez_col = tuple(int(c * rng.uniform(0.08, 0.5)) for c in body_col)
    sd.rectangle([wx - bez, wy - bez, wx + win_w + bez, wy + win_h + bez], fill=bez_col)
    # printed legends on the case: a label above or below the window, and button names
    bodyfg = tuple(255 - c if abs(c - 128) > 40 else (0 if c > 128 else 255) for c in body_col)
    for _ in range(rng.choice([0, 1, 1, 2])):
        txt = _legend(rng, split, rng.choice(["word", "word", "unit"]))
        f = pick_font(rng, split, base_h * rng.uniform(0.22, 0.4))
        if rng.random() < 0.5 and wy - bez - f.size * 1.6 > by:
            tx, ty = wx + rng.uniform(0, win_w * 0.6), wy - bez - f.size * 0.4
        else:
            tx, ty = wx + rng.uniform(0, win_w * 0.6), wy + win_h + bez + f.size * 1.3
        if ty + f.size < by + bh and tx + f.getlength(txt) < bx + bw:
            sd.text((tx, ty), txt, font=f, fill=bodyfg, anchor="ls")
            lines.append({"text": txt, "quad": _quad(*sd.textbbox((tx, ty), txt, font=f, anchor="ls")), "role": "label", "kind": "print", "tech": "print", "h": round(float(f.size), 1)})
    yb = wy + win_h + bez + int(bh * 0.07)
    nb = rng.randint(0, 5)
    for k in range(nb):
        rx = bx + bw * (k + 1) / (nb + 1)
        r = min(bw, bh) * rng.uniform(0.03, 0.065)
        if yb + 2 * r < by + bh - 4:
            sd.ellipse([rx - r, yb, rx + r, yb + 2 * r], fill=tuple(int(c) for c in nrng.uniform(20, 235, 3)), outline=(20, 20, 20))
            if rng.random() < 0.6:
                txt = rng.choice(BUTTONS)
                f = pick_font(rng, split, max(9.0, r * rng.uniform(0.7, 1.1)))
                tx, ty = rx - f.getlength(txt) / 2, yb + 2 * r + f.size * 1.25
                if ty < by + bh - 2 and tx > bx and tx + f.getlength(txt) < bx + bw:
                    sd.text((tx, ty), txt, font=f, fill=bodyfg, anchor="ls")
                    lines.append({"text": txt, "quad": _quad(*sd.textbbox((tx, ty), txt, font=f, anchor="ls")), "role": "label", "kind": "print", "tech": "print", "h": round(float(f.size), 1)})
    mask = np.zeros((H, W), np.float32)
    mim = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mim).rounded_rectangle([bx, by, bx + bw, by + bh], radius=rad, fill=255)
    mask = np.asarray(mim, dtype=np.float32) / 255.0
    scene = np.asarray(sim, dtype=np.float32)
    if sev != "clean" or rng.random() < 0.4:
        scene = case_shading(scene, mask, rng, {"clean": 0.3, "light": 0.6, "photo": 1.0, "heavy": 1.2}[sev])
    scene[wy : wy + win_h, wx : wx + win_w] = win
    # the window's lines moved into scene coordinates; legends on the case were drawn there already
    for k, ln in enumerate(lines[:win_lines]):
        ln["quad"] = [[px + wx, py + wy] for px, py in ln["quad"]]
    ignore = [[b[0] + wx, b[1] + wy, b[2] + wx, b[3] + wy] for b in ignore]
    window_quad = _quad(wx, wy, wx + win_w, wy + win_h)

    # --- camera
    hm = np.eye(3)
    if sev != "clean":
        src, dst = ph.corner_jitter(W, H, nrng, nrng.uniform(0.02, 0.12 if sev != "heavy" else 0.2), rot_deg=nrng.uniform(0.0, 12.0))
        hm = ph.homography(src, dst)
        scene = ph.warp(scene, hm, (W, H), scene.reshape(-1, 3).mean(0))
    scene, cam = ph.photo(scene, nrng, sev, extent=min(1.5, base_h / 40.0))
    par["camera"] = cam
    for ln in lines:
        ln["quad"] = ph.apply_h(hm, np.array(ln["quad"], dtype=np.float64))
    ignore_q = [ph.apply_h(hm, np.array(_quad(*b), dtype=np.float64)) for b in ignore]
    window_q = ph.apply_h(hm, np.array(window_quad, dtype=np.float64))
    k_turn = turns if turns is not None else (rng.choice([1, 2, 3]) if category == "turned" else 0)
    for _ in range(k_turn):  # np.rot90 turns counter-clockwise
        Hc, Wc, _ = scene.shape
        scene = np.rot90(scene)
        rot = lambda p: np.stack([p[:, 1], Wc - p[:, 0]], 1)  # noqa: E731
        for ln in lines:
            ln["quad"] = rot(np.asarray(ln["quad"]))
        ignore_q = [rot(q) for q in ignore_q]
        window_q = rot(window_q)
    Hc, Wc, _ = scene.shape
    shrink = min(1.0, max_side / max(Hc, Wc))  # keep pictures to a size the detector trainer reads quickly; truth scales with the pixels
    if shrink < 1.0:
        nw, nh = int(round(Wc * shrink)), int(round(Hc * shrink))
        scene = np.asarray(Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS), dtype=np.float32)
        sx, sy = nw / Wc, nh / Hc
        for ln in lines:
            ln["quad"] = np.asarray(ln["quad"]) * [sx, sy]
        ignore_q = [np.asarray(q) * [sx, sy] for q in ignore_q]
        window_q = np.asarray(window_q) * [sx, sy]
        Hc, Wc = nh, nw
    r2 = lambda p: [[round(float(a), 2), round(float(b), 2)] for a, b in np.asarray(p)]  # noqa: E731
    for ln in lines:
        ln["quad"] = r2(ln["quad"])
    box = lambda q: [round(float(np.asarray(q)[:, 0].min()), 1), round(float(np.asarray(q)[:, 1].min()), 1), round(float(np.asarray(q)[:, 0].max()), 1), round(float(np.asarray(q)[:, 1].max()), 1)]  # noqa: E731
    return {
        "image": np.clip(scene + 0.5, 0, 255).astype(np.uint8), "lines": lines, "ignore": [box(q) for q in ignore_q], "window": box(window_q), "window_quad": r2(window_q),
        "turns_ccw": k_turn, "severity": sev, "category": category, "layout": layout, "tech": tech, "kind": kind, "size": [Wc, Hc], "optics": par["optics"], "camera": cam,
        "style": f"{category}/{layout}/{tech}{kind}/{sev}", "pocket": pocket,
    }  # fmt: skip
