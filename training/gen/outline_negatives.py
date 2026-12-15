"""Cuts generated no-document photo sheets into negatives for the document outline model.

    uv run python -m gen.outline_negatives --sheets DIR --out DIR [--val-sheets 10] [--dropped FILE]

A sheet is a 3 x 3 grid of separate photographs, generated from a prompt that names, for every cell, the scene (a desk, a keyboard, a
folded napkin, a closed book, a picture frame ...) and states that no paper, card, document or printed text appears. A cell carries no
corners at all, so there is no label to write or edit: the prompt is the only truth. Each cell was looked at once against its prompt and
dropped if a document, card, paper or printed text appeared; `--dropped` lists `sheet:cell` pairs (1-based) removed that way.

Output (same array format as `gen.outline_scene`): `<out>/train` and `<out>/val` (the last `--val-sheets` sheets, held out by sheet), each with
`images.npy` (a 288 x 288 square per cell), `corners.npy` (zeros), `meta.jsonl` (`presence` 0, the prompt's scene and category) and
`manifest.json` (source, counts, the drop list).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from gen.display_ai import split_sheet

SIZE = 288


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-sheets", type=int, default=10)
    ap.add_argument("--dropped", help="text file, one `sheet:cell` per line")
    a = ap.parse_args()
    dropped = {tuple(map(int, ln.split(":"))) for ln in Path(a.dropped).read_text().split() if ":" in ln} if a.dropped else set()
    files = sorted(Path(a.sheets).glob("n*.png"))
    val_from = len(files) - a.val_sheets
    sets: dict[str, list] = {"train": [], "val": []}
    for k, f in enumerate(files):
        info = json.loads(f.with_suffix(".json").read_text())
        cells = split_sheet(Image.open(f).convert("RGB"), 3)
        for c, (im, cell) in enumerate(zip(cells, info["cells"], strict=True), 1):
            if (info["id"], c) in dropped:
                continue
            im = im.resize((SIZE, SIZE), Image.LANCZOS)
            sets["val" if k >= val_from else "train"].append((np.asarray(im), {"scene": "ai_negative", "source": "generated, no-document prompt", "sheet": info["id"], "cell": c,
                                                                             "category": cell["category"], "prompt_scene": cell["scene"], "size": [SIZE, SIZE], "presence": 0.0}))  # fmt: skip
    for name, items in sets.items():
        d = Path(a.out) / name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "images.npy", np.stack([x[0] for x in items]))
        np.save(d / "corners.npy", np.zeros((len(items), 4, 2), dtype=np.float32))
        with open(d / "meta.jsonl", "w") as fh:
            for x in items:
                fh.write(json.dumps(x[1]) + "\n")
        (d / "manifest.json").write_text(json.dumps({"n": len(items), "sheets": len(files), "dropped_cells": sorted(f"{s}:{c}" for s, c in dropped), "split": name,
                                                      "note": "negatives: no corners, no labels; the prompt names the scene"}, indent=1))  # fmt: skip
        print(name, len(items))


if __name__ == "__main__":
    main()
