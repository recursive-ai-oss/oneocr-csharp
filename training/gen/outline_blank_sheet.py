"""Contact sheet of a generated picture set with the exact quads drawn: python -m gen.outline_blank_sheet DATA_DIR OUT.png [COUNT]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

d = Path(sys.argv[1])
imgs = np.load(d / "images.npy", mmap_mode="r")
cors = np.load(d / "corners.npy")
metas = [json.loads(line) for line in open(d / "meta.jsonl")]
n = min(int(sys.argv[3]) if len(sys.argv) > 3 else 24, len(imgs))
cols, size = 6, imgs.shape[1]
sheet = Image.new("RGB", (cols * size, ((n + cols - 1) // cols) * size))
for i in range(n):
    im = Image.fromarray(np.array(imgs[i]))
    w, h = metas[i]["size"]
    q = [(float(x) * w, float(y) * h) for x, y in cors[i]]
    ImageDraw.Draw(im).line(q + [q[0]], fill=(255, 0, 0), width=1)
    sheet.paste(im, ((i % cols) * size, (i // cols) * size))
sheet.save(sys.argv[2])
