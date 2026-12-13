#!/usr/bin/env python3
"""Contact sheets with a 10% grid for marking document corners by eye: montage.py OUT_PREFIX FILE... (six tiles per sheet, 3 x 2).
With --quads FILE.json (name -> 4 corners as fractions) the marked corners are drawn on top, to check them."""
import json, sys
from PIL import Image, ImageDraw

T = 400
args = sys.argv[1:]
quads = {}
if args and args[0] == "--quads":
    quads = json.load(open(args[1]))
    args = args[2:]
prefix, files = args[0], args[1:]
for s in range(0, len(files), 6):
    sheet = Image.new("RGB", (3 * T, 2 * T), (255, 255, 255))
    for k, f in enumerate(files[s:s + 6]):
        im = Image.open(f).convert("RGB")
        sc = min(T / im.width, T / im.height)
        w, h = round(im.width * sc), round(im.height * sc)
        tile = im.resize((w, h))
        d = ImageDraw.Draw(tile)
        for g in range(1, 10):
            x, y = g * w / 10, g * h / 10
            d.line([(x, 0), (x, h)], fill=(255, 0, 255) if g == 5 else (0, 255, 255), width=1)
            d.line([(0, y), (w, y)], fill=(255, 0, 255) if g == 5 else (0, 255, 255), width=1)
            d.text((x + 2, 2), str(g), fill=(255, 255, 0))
            d.text((2, y + 1), str(g), fill=(255, 255, 0))
        name = f.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        d.text((w - 40, h - 12), name[-6:], fill=(255, 80, 80))
        if name in quads:
            pts = [(x * w, y * h) for x, y in quads[name]]
            d.line(pts + [pts[0]], fill=(255, 0, 0), width=2)
        sheet.paste(tile, ((k % 3) * T, (k // 3) * T))
    sheet.save(f"{prefix}{s // 6:02d}.jpg", quality=85)
    print(f"{prefix}{s // 6:02d}.jpg", [f.rsplit('/', 1)[-1] for f in files[s:s + 6]])
