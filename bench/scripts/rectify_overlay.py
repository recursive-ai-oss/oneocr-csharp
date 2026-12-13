#!/usr/bin/env python3
"""Contact sheets of marked (green) and found (red) outlines: rectify_overlay.py OUTPREFIX DIR FOUND.json [NAME...]"""
import json, os, sys
from PIL import Image, ImageDraw
prefix, d, fp = sys.argv[1:4]
names = sys.argv[4:]
found = json.load(open(fp))
T = 400
sheets = []
for s in range(0, len(names), 6):
    sheet = Image.new('RGB', (3 * T, 2 * T), (255, 255, 255))
    for k, n in enumerate(names[s:s + 6]):
        p = next(os.path.join(d, n + e) for e in ('.png', '.jpg', '.jpeg') if os.path.exists(os.path.join(d, n + e)))
        im = Image.open(p).convert('RGB')
        sc = min(T / im.width, T / im.height)
        tile = im.resize((round(im.width * sc), round(im.height * sc)))
        dr = ImageDraw.Draw(tile)
        t = json.load(open(os.path.join(d, n + '.json')))
        if t.get('corners'):
            pts = [(x * sc, y * sc) for x, y in t['corners']]
            dr.line(pts + [pts[0]], fill=(0, 255, 0), width=2)
        if found.get(n):
            pts = [(x * sc, y * sc) for x, y in found[n]]
            dr.line(pts + [pts[0]], fill=(255, 0, 0), width=2)
        dr.text((4, 4), n, fill=(255, 255, 0))
        sheet.paste(tile, ((k % 3) * T, (k // 3) * T))
    sheet.save(f'{prefix}{s // 6:02d}.jpg', quality=85)
    print(f'{prefix}{s // 6:02d}.jpg')
