"""Check-only reading of one real display line under a sweep of crop margins (never training data, never used to pick a checkpoint).

    uv run python -m eval.seg7_real_line --image FILE --id issue1 --text 36.0 --model NAME=CKPT [--model ...]

The photo is checked against its pinned SHA-256 in data/seg7_real_truth.json and turned upright as `gen.seg7_real` does; the truth box of the
line whose text is `--text` is cut with every combination of horizontal and vertical margins (fractions of the box height) and each crop is read
greedily by every model. The crop the reading stage cuts differs a little from any of these, so the sweep shows how stable a reading is, not what the
engine will print.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval.ms_lines import greedy, load_model
from gen.seg7_real import TRUTH
from models.crnn import input_height
from train.data import to_input

MARGINS_X = (0.1, 0.3, 0.5, 0.8)
MARGINS_Y = (0.05, 0.2, 0.4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--model", action="append", required=True)
    a = ap.parse_args()
    doc = json.loads(TRUTH.read_text(encoding="utf-8"))
    rec = next(i for i in doc["images"] if i["id"] == a.id)
    data = Path(a.image).read_bytes()
    if hashlib.sha256(data).hexdigest() != rec["sha256"]:
        raise SystemExit("SHA-256 differs from the pinned one")
    up = Image.open(a.image).convert("RGB").rotate(90, expand=True)
    u0, v0, u1, v1 = next(ln for ln in rec["lines"] if ln["text"] == a.text)["box_upright"]
    hh = v1 - v0
    models = []
    for item in a.model:
        name, ckpt = item.split("=", 1)
        m, ck = load_model(ckpt)
        models.append((name, m, ck["charset"]))
    ok = {name: 0 for name, _, _ in models}
    total = 0
    for mx in MARGINS_X:
        for my in MARGINS_Y:
            crop = up.crop((max(0, int(u0 - mx * hh)), max(0, int(v0 - my * hh)), int(u1 + mx * hh), int(v1 + my * hh))).convert("L")
            h = input_height(models[0][1].config)
            crop = crop.resize((max(8, round(crop.width * h / crop.height)), h), Image.BICUBIC)
            x = torch.from_numpy(np.asarray(crop, dtype=np.uint8).copy())[None, None]
            widths = torch.tensor([crop.width])
            row = []
            total += 1
            for name, m, charset in models:
                with torch.no_grad():
                    lg = m(to_input(x, "cuda"), widths).float().cpu()[0, : m.out_len(crop.width)]
                hyp = greedy(lg, charset)
                ok[name] += hyp.replace(" ", "") == a.text
                row.append(f"{name}={hyp!r}")
            print(f"margin x {mx} y {my}: " + "  ".join(row))
    print({k: f"{v}/{total}" for k, v in ok.items()}, "read exactly")


if __name__ == "__main__":
    main()
