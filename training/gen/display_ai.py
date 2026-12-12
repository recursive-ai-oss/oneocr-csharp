#!/usr/bin/env python3
"""Cuts generated device-photo sheets into one photo per cell and writes the intended readout beside each.

    python3 -m gen.display_ai split --sheets DIR --out DIR [--checked FILE]

A sheet is a g x g grid of separate photographs with white borders, generated from a prompt that states, for every cell, the device and the
exact characters its display must show. The prompt's string is the only truth: the cell's text is never produced by reading the image.
Each cell is then kept or dropped as a whole by comparing the rendered digits with that string (a visual check listed in `--checked`:
setting -> sheet id ->
cell numbers dropped); a dropped cell is never edited into a different label. Cells of unchecked sheets are written with `"checked": false`
so that no trainer picks them up before a check has been made.

A blood-pressure prompt gives "sys / dia / pulse"; the three values are shown side by side, so the line text is the values separated by one
space.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def gutters(gray: np.ndarray, axis: int, g: int, slack: int = 30) -> list[int]:
    """Centres of the g-1 white borders between cells: near each expected position, the line of pixels that is brightest and flattest."""
    n = gray.shape[axis]
    prof = gray.mean(axis=1 - axis)
    flat = gray.std(axis=1 - axis)
    out = []
    for k in range(1, g):
        c = round(k * n / g)
        lo, hi = max(1, c - slack), min(n - 1, c + slack)
        score = prof[lo:hi] - 0.5 * flat[lo:hi]
        out.append(lo + int(np.argmax(score)))
    return out


def split_sheet(img: Image.Image, g: int, border: int = 6) -> list[Image.Image]:
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    xs = [0] + gutters(gray, 1, g) + [img.width]
    ys = [0] + gutters(gray, 0, g) + [img.height]
    cells = []
    for r in range(g):
        for c in range(g):
            x0, x1 = xs[c] + (border if c else 0), xs[c + 1] - (border if c < g - 1 else 0)
            y0, y1 = ys[r] + (border if r else 0), ys[r + 1] - (border if r < g - 1 else 0)
            cells.append(img.crop((x0, y0, x1, y1)))
    return cells


def line_text(device: str, truth: str) -> str:
    return " ".join(p.strip() for p in truth.split("/")) if device == "blood pressure monitor" else truth


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split"])
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--checked", help="JSON: sheet id -> list of 1-based cell numbers dropped by the check; sheets absent from it are unchecked"
    )
    a = ap.parse_args()
    checked = json.loads(Path(a.checked).read_text()) if a.checked else {}
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for jf in sorted(Path(a.sheets).glob("*.json")):
        meta = json.loads(jf.read_text())
        png = jf.with_suffix(".png")
        if not png.exists():
            continue
        g = meta["grid"]
        sid = jf.stem
        cells = split_sheet(Image.open(png).convert("RGB"), g)
        ck = {k: v for k, v in checked.get(meta["setting"], {}).items() if k != "note"}
        dropped = set(ck.get(sid, []))
        for k, (img, (device, truth)) in enumerate(zip(cells, meta["cells"], strict=True), 1):
            cid = f"ai-{sid}-{k}"
            img.save(out / "images" / f"{cid}.jpg", quality=92)
            row = {"id": cid, "sheet": sid, "cell": k, "device": device, "prompt_truth": truth, "text": line_text(device, truth)}
            row |= {"checked": sid in ck, "kept": (sid in ck) and k not in dropped}
            row |= {"setting": meta["setting"], "source": "ai_generated_photo"}
            rows.append(row)
    (out / "cells.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    n_chk = sum(r["checked"] for r in rows)
    print(f"{len(rows)} cells ({n_chk} eye-checked, {sum(r['kept'] for r in rows)} kept) -> {out}")


if __name__ == "__main__":
    main()
