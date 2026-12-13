#!/usr/bin/env python3
"""Builds a real-photo evaluation directory from marked corners: mkset.py OUTDIR MARKS.json... -- sources
marks files map image stem -> 4 corners as fractions (clockwise from the top-left); images are looked up as <stem>.png|jpg in the source directories,
with <stem>.json beside the image giving the words and kind (AI photos), or in DIR/words.json (stem -> {words, kind})."""
import json, os, shutil, sys
from PIL import Image

out = sys.argv[1]
i = sys.argv.index("--")
marks = {}
for m in sys.argv[2:i]:
    marks.update(json.load(open(m)))
srcs = sys.argv[i + 1:]
os.makedirs(out, exist_ok=True)
n = 0
for stem, q in marks.items():
    for d in srcs:
        for ext in (".png", ".jpg"):
            p = os.path.join(d, stem + ext)
            if not os.path.exists(p):
                continue
            im = Image.open(p)
            meta = {}
            mp = os.path.join(d, stem + ".json")
            if os.path.exists(mp):
                meta = json.load(open(mp))
            dst = os.path.join(out, stem + ext)
            if not os.path.exists(dst):
                shutil.copy(p, dst)
            json.dump({"corners": None if q is None else [[x * im.width, y * im.height] for x, y in q], "words": meta.get("words"), "kind": meta.get("kind")}, open(os.path.join(out, stem + ".json"), "w"))
            n += 1
print(n, "photos")
