"""Builds the real slice of the display dev set from data/seg7_real_truth.json and image files fetched by hand into a directory.

    uv run python -m gen.seg7_real --images DIR --out DEV_ROOT

Images are checked against their SHA-256; the truth boxes of a photo that is shown turned are given in the upright frame and mapped back to the
file's pixels, so the scorer's boxes match what the engines see. Output layout as the synthetic sets: <out>/seg7-dev-real/{pages,truth,lines}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

from gen.seg7 import OUT_H
from gen import seg7_photo  # noqa: F401  (keeps the import graph of the generator in one place)

TRUTH = Path(__file__).resolve().parents[1] / "data" / "seg7_real_truth.json"


def to_file_frame(box, up) -> list[list[float]]:
    """Upright box (u0, v0, u1, v1) of an image turned 90 degrees counter-clockwise for display -> quad in the file's pixels, reading order."""
    u0, v0, u1, v1 = box
    w = up["width"]
    pts = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    # PIL rotate(90): file (x, y) -> upright (y, w - x), so x = w - v, y = u
    return [[w - v, u] for u, v in pts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    doc = json.loads(TRUTH.read_text(encoding="utf-8"))
    root = Path(a.out) / "seg7-dev-real"
    for sub in ("pages", "truth", "lines/images"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    labels = []
    for im in doc["images"]:
        src = Path(a.images) / im["file"]
        if not src.exists():
            print(f"missing {src}")
            continue
        if hashlib.sha256(src.read_bytes()).hexdigest() != im["sha256"]:
            raise SystemExit(f"{src}: SHA-256 differs from the pinned one")
        pid = f"seg7-dev-real-{im['id']}"
        img = Image.open(src).convert("RGB")
        img.save(root / "pages" / f"{pid}.png")
        lines = []
        for k, ln in enumerate(im["lines"]):
            quad = to_file_frame(ln["box_upright"], im["upright"])
            lines.append({"text": ln["text"], "quad": quad})
            up = img.rotate(90, expand=True)
            u0, v0, u1, v1 = ln["box_upright"]
            hh = v1 - v0
            crop = up.crop((max(0, int(u0 - 0.3 * hh)), max(0, int(v0 - 0.2 * hh)), int(u1 + 0.3 * hh), int(v1 + 0.2 * hh))).convert("L")
            crop = crop.resize((max(8, round(crop.width * OUT_H / crop.height)), OUT_H), Image.BICUBIC)
            lid = f"{pid}-l{k}"
            crop.save(root / "lines" / "images" / f"{lid}.png")
            labels.append({"id": lid, "text": ln["text"], "vis": ln["text"], "w": crop.width, "h": OUT_H, "lang": "seg7", "degr": "real", "vertical": False, "src": "real", "font": im["display"]})  # fmt: skip
        truth = {"id": pid, "real": True, "size": list(img.size), "lines": lines, "source": im["source"], "license": im["license"],
                 "truth_method": doc["note"], "legends_not_in_truth": im.get("legends_not_in_truth", [])}  # fmt: skip
        (root / "truth" / f"{pid}.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")
    (root / "lines" / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels), encoding="utf-8")
    print(f"{len(labels)} real lines -> {root}")


if __name__ == "__main__":
    main()
