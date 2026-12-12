#!/usr/bin/env python3
"""Build the real device-photo evaluation set for display reading from the held-out photos of `display_real_split.json`.

    python3 display_real_eval.py build --raw RAW --truth ../data/display_real_eval_truth.json --out SET_DIR [--split ../data/display_real_split.json]
    python3 display_real_eval.py grid  --raw RAW --out DIR IDS...       # gridded views, for reading truth by eye

RAW holds the downloads: `yuva/` (coco.json + img/ as unzipped from the Mendeley record), `dc/<id>.jpg` (the open originals of the thermometer
sample), `commons1280/<cNNNN>.jpg` (renditions fetched by display_commons.py), `oxford/` when the archive is reachable. Every photo is turned upright
(EXIF) and shrunk so its long side is at most 1600 px; truth boxes live in these processed coordinates.

SET_DIR gets `pages/<id>.jpg`, `truth/<id>.json` + `.txt` in the layout of the synthetic display sets (`lines`: text and quad; plus `real`, `source`,
`device`, `style`, `licence`), `manifest.json` (per file: source URL, licence, author, SHA-256 of the processed page) and `SHA256SUMS`.

Truth is made differently per source and is eval-only:
* YUVA EB: the dataset's own digit boxes give the digit string and the readout box; the decimal point (always before the last digit on these meters,
  checked on every photo by eye) is added, photos where it could not be confirmed are left out.
* DataCluster sample and Wikimedia Commons: read by eye, one line per display readout (value, with point, minus, unit letters where they are part of
  the reading) and a box drawn around it, then each readout was looked at again cut out of the page next to its text.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

MAX_SIDE = 1600


def process(src: Path) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    s = MAX_SIDE / max(im.size)
    return im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS) if s < 1 else im


def yuva_truth(raw: Path, split: dict) -> dict:
    """digit string + readout box per held-out YUVA photo, in processed coordinates; the decimal point goes before the last digit."""
    coco = json.loads((raw / "yuva" / "coco.json").read_text())
    cat = {c["id"]: c["name"].split()[-1] for c in coco["categories"]}
    by = collections.defaultdict(list)
    for a in coco["annotations"]:
        by[a["image_id"]].append(a)
    held = set(split["sources"]["yuva_eb"]["held_out"])
    skip = set(split["sources"]["yuva_eb"].get("unconfirmed_point", []))
    out = {}
    for p in sorted((raw / "yuva" / "img").rglob("*.JPG")):
        key = f"{p.parent.name}/{p.name}"
        if key not in held or key in skip:
            continue
        for im in coco["images"]:
            if re.search(rf"-{p.stem}\.\w+$", im["file_name"]):
                an = sorted(by[im["id"]], key=lambda a: a["bbox"][0])
                digits = "".join(cat[a["category_id"]] for a in an)
                s = min(1.0, MAX_SIDE / max(im["width"], im["height"]))
                x0, y0 = min(a["bbox"][0] for a in an), min(a["bbox"][1] for a in an)
                x1, y1 = max(a["bbox"][0] + a["bbox"][2] for a in an), max(a["bbox"][1] + a["bbox"][3] for a in an)
                out[f"yuva-{p.stem}"] = {"file": str(p), "source": "yuva_eb", "device": "energy meter", "style": "lcd " + p.parent.name.split(")")[-1].strip().lower(),
                                         "lines": [{"text": digits[:-1] + "." + digits[-1], "box": [round(v * s) for v in (x0, y0, x1, y1)]}]}  # fmt: skip
    return out


def build(raw: Path, truth_file: Path, out: Path, split_file: Path) -> None:
    split = json.loads(split_file.read_text())
    hand = json.loads(truth_file.read_text())
    items = yuva_truth(raw, split)
    for pid, t in hand["photos"].items():
        items[pid] = t
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(exist_ok=True)
    manifest = {}
    for pid, t in sorted(items.items()):
        src = Path(t["file"]) if os.path.isabs(t["file"]) else raw / t["file"]
        im = process(src)
        dest = out / "pages" / f"{pid}.jpg"
        im.save(dest, quality=92)
        lines = []
        for ln in t["lines"]:
            x0, y0, x1, y1 = ln["box"]
            lines.append({"text": ln["text"], "quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]})
        rec = {"id": pid, "real": True, "source": t["source"], "device": t["device"], "style": t["style"], "size": list(im.size), "lines": lines}
        (out / "truth" / f"{pid}.json").write_text(json.dumps(rec, ensure_ascii=False))
        (out / "truth" / f"{pid}.txt").write_text("\n".join(ln["text"] for ln in lines) + "\n")
        manifest[pid] = {k: t.get(k) for k in ("source", "device", "style", "licence", "licence_url", "author", "page", "origin")} | {"sha256": hashlib.sha256(dest.read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    sums = sorted((hashlib.sha256(p.read_bytes()).hexdigest(), str(p.relative_to(out))) for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for h, n in sums))
    print(len(manifest), "photos;", sum(len(t["lines"]) for t in items.values()), "readout lines")


def grid(raw: Path, out: Path, ids: list[str]) -> None:
    """Gridded copies (lines every 100 px, labelled in processed coordinates) so a box can be read off by eye."""
    out.mkdir(parents=True, exist_ok=True)
    for pid in ids:
        src = next(iter((raw / "commons1280").glob(f"{pid}.jpg")), None) or next(iter((raw / "dc").glob(f"{pid}.jpg")), None)
        im = process(src)
        d = ImageDraw.Draw(im, "RGBA")
        font = ImageFont.load_default(size=26)
        for x in range(0, im.width, 100):
            d.line([(x, 0), (x, im.height)], fill=(255, 0, 255, 90), width=1)
            d.text((x + 2, 2), str(x), fill=(255, 255, 0, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0, 255))
        for y in range(0, im.height, 100):
            d.line([(0, y), (im.width, y)], fill=(0, 255, 255, 90), width=1)
            d.text((2, y + 2), str(y), fill=(255, 255, 0, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0, 255))
        im.save(out / f"{pid}.jpg", quality=85)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--raw", type=Path, required=True)
    b.add_argument("--truth", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--split", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "display_real_split.json")
    g = sub.add_parser("grid")
    g.add_argument("--raw", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("ids", nargs="+")
    a = ap.parse_args()
    build(a.raw, a.truth, a.out, a.split) if a.cmd == "build" else grid(a.raw, a.out, a.ids)
