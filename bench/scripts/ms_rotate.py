"""Writes tilted copies of pages of a multi-script set, for checking the page angle search.

usage: ms_rotate.py DEV_ROOT OUT_ROOT SET PAGES ANGLES
  PAGES   number of pages taken from the start of the set
  ANGLES  comma-separated degrees, counter-clockwise positive (PIL's convention)

Output: OUT_ROOT/<SET>-r<angle>/pages/<page>.png, the page turned with the white page colour filling the corners.
"""
import os
import sys

from PIL import Image

dev, out, set_name, count, angles = sys.argv[1:6]
for a in (float(x) for x in angles.split(",")):
    d = os.path.join(out, f"{set_name}-r{a:+.0f}", "pages")
    os.makedirs(d, exist_ok=True)
    for f in sorted(os.listdir(os.path.join(dev, set_name, "pages")))[: int(count)]:
        im = Image.open(os.path.join(dev, set_name, "pages", f)).convert("L")
        im.rotate(a, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255).save(os.path.join(d, f))
