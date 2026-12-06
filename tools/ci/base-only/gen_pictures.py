#!/usr/bin/env python3
"""Small Latin pictures that read poorly: the weak-page paths of the page reader.

    uv run --with pillow python tools/ci/base-only/gen_pictures.py [--out testdata/base-only]

Short lists, a blurred code, a row of tiny italic words, pages skewed 12-32 degrees, pages turned by a quarter, a half and
three quarters, and a faint low-contrast note. The text is made up here, the fonts are DejaVu and Liberation (SIL OFL /
Bitstream Vera licence), the pictures are CC0. Output is deterministic for one Pillow version; the committed files are the
reference and tools/ci/base-only-check.sh reads them as they are.
"""
import argparse
import os
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = "/usr/share/fonts/truetype/"
DEJAVU = FONTS + "dejavu/DejaVuSans.ttf"
DEJAVU_OBLIQUE = FONTS + "dejavu/DejaVuSans-Oblique.ttf"
LIBERATION = FONTS + "liberation/LiberationSans-Regular.ttf"
SERIF = FONTS + "liberation/LiberationSerif-Regular.ttf"


def canvas(w, h, bg=255):
    return Image.new("L", (w, h), bg)


def lines(img, font_path, size, rows, x, y, gap=1.45, ink=0):
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(font_path, size)
    for r in rows:
        d.text((x, y), r, font=f, fill=ink)
        y += int(size * gap)
    return img


def short_list():
    return lines(canvas(520, 190), DEJAVU, 30, ["Milk and eggs", "Bread", "Coffee beans, dark"], 24, 20)


def stock_blur():
    img = canvas(520, 170)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(DEJAVU, 38)
    d.text((26, 20), "Stock check", font=f, fill=0)
    d.text((26, 90), "Bin code:", font=f, fill=0)
    code = canvas(260, 60)
    ImageDraw.Draw(code).text((6, 6), "K7M-205", font=f, fill=70)
    img.paste(code.filter(ImageFilter.GaussianBlur(2.6)), (240, 82))
    return img


def tiny_words():
    img = canvas(1100, 64)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(DEJAVU_OBLIQUE, 11)
    d.text((14, 14), "market station garden morning journey evening harbour bridge letter", font=f, fill=60)
    return img


def tiny_words_wide():
    img = canvas(900, 120)
    f = ImageFont.truetype(SERIF, 12)
    d = ImageDraw.Draw(img)
    d.text((10, 10), "river window kitchen number printed account balance summary", font=f, fill=40)
    d.text((10, 34), "paper pencil season forward amount payment received thanks", font=f, fill=40)
    return img


def note_faint():
    img = canvas(560, 150, 235)
    return lines(img, LIBERATION, 26, ["Meeting moved to Tuesday", "Room 4, second floor"], 22, 24, ink=150)


def block(rows=("Morning train to the coast", "Meet at the station", "Bring a map and water", "Return before sunset"),
          size=30, font=LIBERATION):
    img = canvas(640, 200)
    return lines(img, font, size, rows, 30, 24, gap=1.4)


def tilted(angle, pad=170, rows=None):
    base = block(*( (rows,) if rows else () ))
    big = canvas(base.width + 2 * pad, base.height + 2 * pad)
    big.paste(base, (pad, pad))
    return big.rotate(angle, resample=Image.BICUBIC, fillcolor=255, expand=False)


def turned(angle):
    return block().rotate(angle, expand=True, fillcolor=255)


def noisy_list():
    rnd = random.Random(7)
    img = lines(canvas(600, 230, 245), SERIF, 28,
                ["Order 4471", "Two cartons, blue", "Deliver Friday", "Call before noon"], 30, 22, ink=30)
    px = img.load()
    for _ in range(2600):
        x, y = rnd.randrange(img.width), rnd.randrange(img.height)
        px[x, y] = max(0, min(255, px[x, y] + rnd.randint(-70, 70)))
    return img.filter(ImageFilter.GaussianBlur(0.8))


PICTURES = {
    "list-short": short_list,
    "stock-blur": stock_blur,
    "words-row": tiny_words,
    "words-rows": tiny_words_wide,
    "note-faint": note_faint,
    "tilt-12": lambda: tilted(12),
    "tilt-20": lambda: tilted(20),
    "tilt-26": lambda: tilted(-26),
    "tilt-32": lambda: tilted(32),
    "turned-90": lambda: turned(90),
    "turned-180": lambda: turned(180),
    "turned-270": lambda: turned(270),
    "turned-tilt-8": lambda: tilted(8).rotate(90, expand=True, fillcolor=255),
    "list-noisy": noisy_list,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "..", "testdata", "base-only"))
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    for name, make in PICTURES.items():
        make().save(os.path.join(out, name + ".png"), optimize=True)
        print(name)


if __name__ == "__main__":
    main()
