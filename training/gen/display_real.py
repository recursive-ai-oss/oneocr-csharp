#!/usr/bin/env python3
"""Converts fetched real display photos to the trainers' formats.

    python3 -m gen.display_real yuva --data DIR --split data/display_real_split.json --out OUT

Detector pages (the layout `train.detect_data.load_display_records` reads): <out>/<split>/images/<id>.png and truth/<id>.json with
`lines` (quad per readout; the union of the dataset's digit boxes), `window` (the display region), `ignore` (none here), plus `wheel`
(mechanical counters are tagged), `source` and `text_exact`.

Recognizer line crops are written only when the dataset's own labels spell the whole readout as shown. YUVA EB labels digits but not
the decimal point, so its readouts are detector data only: a string rebuilt from digit boxes would be a wrong CTC label wherever a
point is visible. Nothing here is read off an image by eye; the held-out photos listed in the split file are never written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

from PIL import Image

MAX_SIDE = 1600  # photos are 2560x1440 phone frames; the detector trains at about 1024 so more resolution is wasted bytes


def held_out_ids(split_path: Path | None, source: str) -> set[str]:
    """File names ("<folder>/<name>" and bare "<name>") that the evaluation split reserves for this source, from the committed split file.

    The file has one section per source with a `held_out` list; the section may sit at the top level or under `sources`.
    """
    if not split_path or not split_path.exists():
        return set()
    doc = json.loads(split_path.read_text(encoding="utf-8"))
    sec = None
    for key in (source, source.replace("_", "-"), source.split("_")[0]):
        sec = doc.get(key) or doc.get("sources", {}).get(key)
        if sec:
            break
    sec = sec or (doc if "held_out" in doc else {})
    names = set(sec.get("held_out", []))
    return names | {n.split("/")[-1] for n in names}


def group_lines(items: list[tuple[list[float], str]]) -> list[list[tuple[list[float], str]]]:
    """Digit boxes ([x, y, w, h], digit) -> readouts: boxes on one row (vertical centres within 0.8 of a digit height; the small digit after
    the
    decimal point sits lower) and no more than three digit heights apart."""
    if not items:
        return []
    hs = sorted(b[3] for b, _ in items)
    mh = hs[len(hs) // 2]
    rows: list[list[tuple[list[float], str]]] = []
    for b, d in sorted(items, key=lambda it: it[0][0]):
        cy = b[1] + b[3] / 2
        for r in rows:
            ry = sum(x[1] + x[3] / 2 for x, _ in r) / len(r)
            gap = b[0] - max(x[0] + x[2] for x, _ in r)
            if abs(cy - ry) < 0.8 * mh and gap < 3.0 * mh:
                r.append((b, d))
                break
        else:
            rows.append([(b, d)])
    return rows


def convert_yuva(data: Path, split_path: Path | None, out: Path) -> None:
    files = data / "files"
    coco = json.loads((files / "coco.json").read_text(encoding="utf-8"))
    cat = {c["id"]: c["name"].split()[-1] for c in coco["categories"]}  # "Text 7" -> "7"
    by_img: dict[str, list] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    zf = zipfile.ZipFile(next(files.rglob("*.zip"))) if list(files.rglob("*.zip")) else None
    members = {}
    names = zf.namelist() if zf else [str(p.relative_to(files)) for p in files.rglob("*") if p.suffix.lower() == ".jpg"]
    for n in names:
        if n.lower().endswith(".jpg"):
            members[int(Path(n).stem)] = n  # global numbering: N.JPG is the image whose labelbox name ends in -N
    held = held_out_ids(split_path, "yuva_eb")
    n_out = 0
    for im in coco["images"]:
        m = re.search(r"-(\d+)\.(?:jpg|JPG)$", im["file_name"])
        num = int(m.group(1)) if m else None
        if num is None or num not in members:
            continue
        pid = f"yuva-{num:03d}"
        if members[num] in held or Path(members[num]).name in held:
            continue
        rows = group_lines([(a["bbox"], cat[a["category_id"]]) for a in by_img.get(im["id"], [])])
        if not rows:
            continue
        img = Image.open(zf.open(members[num]) if zf else (files / members[num])).convert("RGB")
        if img.size != (im["width"], im["height"]):
            continue  # labelled on a different crop than the raw frame: the boxes would not match
        s = min(1.0, MAX_SIDE / max(img.size))
        if s < 1:
            img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
        split = "val" if int(hashlib.sha256(pid.encode()).hexdigest(), 16) % 10 == 0 else "train"
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "truth").mkdir(parents=True, exist_ok=True)
        lines = []
        for r in rows:
            x0 = min(b[0] for b, _ in r) * s
            y0 = min(b[1] for b, _ in r) * s
            x1 = max(b[0] + b[2] for b, _ in r) * s
            y1 = max(b[1] + b[3] for b, _ in r) * s
            pad = 0.08 * (y1 - y0)
            x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
            digits = "".join(d for _, d in r)
            lines.append({"quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "text": None, "digits": digits})
        allp = [p for ln in lines for p in ln["quad"]]
        allx0, ally0 = min(p[0] for p in allp), min(p[1] for p in allp)
        allx1, ally1 = max(p[0] for p in allp), max(p[1] for p in allp)
        hh = max(q["quad"][2][1] - q["quad"][0][1] for q in lines)
        win = [allx0 - 0.5 * hh, ally0 - 0.4 * hh, allx1 + 0.5 * hh, ally1 + 0.4 * hh]
        img.save(out / split / "images" / f"{pid}.png")
        (out / split / "truth" / f"{pid}.json").write_text(
            json.dumps(
                {
                    "id": pid,
                    "size": list(img.size),
                    "lines": lines,
                    "ignore": [],
                    "window": win,
                    "tech": "seg7-real",
                    "source": "yuva_eb",
                    "wheel": False,
                    "text_exact": False,
                    "label_note": "dataset digit boxes unioned per row; the decimal point is not labelled",
                }
            ),
            encoding="utf-8",
        )
        n_out += 1
    print(f"yuva: {n_out} photos -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["yuva"])
    ap.add_argument("--data", required=True, help="the source's fetched directory (…/display/v1/<source>)")
    ap.add_argument("--split", default=str(Path(__file__).resolve().parents[1] / "data" / "display_real_split.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"yuva": convert_yuva}[a.source](Path(a.data), Path(a.split), Path(a.out))


if __name__ == "__main__":
    main()
