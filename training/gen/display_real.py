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

from PIL import Image, ImageOps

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


def convert_zenodo(data: Path, out: Path, n_lines: int, seed: int) -> None:
    """Single-digit LCD crops (folder name = the digit) -> recognizer lines of 3-8 digits.

    The dataset supplies one labelled digit per image, so a line is built by placing crops side by side with a small random gap on a
    background of the crops' own median grey; its text is the folders' digits, exact by construction. These lines carry no decimal point,
    colon or minus. Lines are tagged `src: lcd-digit-crops`.
    """
    import random

    import numpy as np

    from gen.seg7 import OUT_H

    rng = random.Random(seed)
    files = sorted((data / "files").rglob("*.png"))
    by_digit: dict[str, list[Path]] = {}
    for f in files:
        if f.parent.name.isdigit() and len(f.parent.name) == 1:
            by_digit.setdefault(f.parent.name, []).append(f)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n_lines):
        k = rng.randint(3, 8)
        digits = [rng.choice("0123456789") for _ in range(k)]
        tiles = [Image.open(rng.choice(by_digit[d])).convert("L") for d in digits]
        h = tiles[0].height
        gap = rng.randint(0, max(1, h // 6))
        bg = int(np.median(np.asarray(tiles[0])))
        canvas = Image.new("L", (sum(t.width for t in tiles) + gap * (k + 1), h), bg)
        x = gap
        for t in tiles:
            canvas.paste(t, (x, 0))
            x += t.width + gap
        canvas = canvas.resize((max(8, round(canvas.width * OUT_H / canvas.height)), OUT_H), Image.BICUBIC)
        lid = f"zen-{i:06d}"
        canvas.save(out / "images" / f"{lid}.png")
        rows.append(
            {"id": lid, "text": "".join(digits), "src": "lcd-digit-crops", "w": canvas.width, "h": OUT_H, "lang": "seg7", "wheel": False}
        )
    (out / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"zenodo: {len(rows)} lines from {len(files)} digit crops -> {out}")


def _oriented_quad(pts: list[tuple[float, float]]) -> list[list[float]]:
    """Tightest rectangle around a polygon along its principal axis, as four corners (top-left first when upright)."""
    import numpy as np

    a = np.asarray(pts, dtype=float)
    c = a.mean(0)
    u, s, vt = np.linalg.svd(a - c, full_matrices=False)
    ang = float(np.arctan2(vt[0][1], vt[0][0]))
    if ang > np.pi / 2:
        ang -= np.pi
    if ang < -np.pi / 2:
        ang += np.pi
    if abs(ang) < np.deg2rad(3):  # nearly upright: an axis-aligned box is the honest one
        ang = 0.0
    ca, sa = np.cos(ang), np.sin(ang)
    r = np.array([[ca, sa], [-sa, ca]])
    q = (a - c) @ r.T
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return [[float(x), float(y)] for x, y in (box @ r + c)]


def _quad_window(quads: list[list[list[float]]]) -> list[float]:
    allp = [p for q in quads for p in q]
    x0, y0 = min(p[0] for p in allp), min(p[1] for p in allp)
    x1, y1 = max(p[0] for p in allp), max(p[1] for p in allp)
    hh = y1 - y0
    return [x0 - 0.15 * hh, y0 - 0.25 * hh, x1 + 0.15 * hh, y1 + 0.25 * hh]


def _is_val(pid: str, mod: int) -> bool:
    return int(hashlib.sha256(f"display-real:{pid}".encode()).hexdigest(), 16) % mod == 0


def _write_pano(out: Path, split: str, pid: str, img, truth: dict) -> None:
    (out / split / "images").mkdir(parents=True, exist_ok=True)
    (out / split / "truth").mkdir(parents=True, exist_ok=True)
    img.save(out / split / "images" / f"{pid}.png")
    (out / split / "truth").joinpath(f"{pid}.json").write_text(json.dumps(truth), encoding="utf-8")


def convert_yandex(data: Path, out: Path, heldout_mod: int = 8) -> None:
    """Water-meter photos: one readout region per photo (the dataset's counter polygon, as an oriented box) and the reading as shipped.

    The reading is the file's own value (decimal point included), but the polygon covers the whole counter, wheels and unit, so the
    box is detector data only. Photos have no device or scene id; the split is a hash of the photo id (1 in `heldout_mod` goes to
    the held-out slice `dev`, never to training).
    """
    import ast
    import csv

    rows = list(csv.DictReader(open(data / "data.csv", encoding="utf-8")))
    n = {"train": 0, "val": 0, "dev": 0}
    for r in rows:
        pid = "yw-" + Path(r["photo_name"]).stem
        loc = ast.literal_eval(r["location"])
        # The dataset's polygon is in the picture as a viewer shows it; a quarter of the files carry an EXIF turn (and the pixels are stored
        # sideways), so without applying it the box lands beside the counter.
        img = ImageOps.exif_transpose(Image.open(data / "images" / r["photo_name"])).convert("RGB")
        w, h = img.size
        s = min(1.0, MAX_SIDE / max(img.size))
        if s < 1:
            img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
        pts = [(p["x"] * img.width, p["y"] * img.height) for p in loc["data"]]
        quad = _oriented_quad(pts)
        if _is_val(pid, heldout_mod):
            split = "dev"
        else:
            split = "val" if _is_val(pid + "v", 20) else "train"
        truth = {
            "id": pid, "size": list(img.size), "lines": [{"quad": quad, "text": None, "digits": r["value"]}], "ignore": [],
            "window": _quad_window([quad]), "tech": "meter-real", "source": "yandex_water_meters", "wheel": True, "text_exact": False,
            "label_note": "dataset counter polygon as an oriented box; mechanical counters",
        }  # fmt: skip
        _write_pano(out, split, pid, img, truth)
        n[split] += 1
    print(f"yandex: {n} -> {out}")


def convert_ssdi(data: Path, out: Path, keep: int = 48) -> None:
    """Webcam frames of one fixed industrial display: each frame has two rows of four digit boxes (label.pickle).

    Every frame shows the same scene, so only `keep` frames spread over the set are used (distinct readings first), as detector
    data; the rest add nothing but near-duplicates. Rows are the union of their digit boxes. The whole set is one display and
    cannot be split by device: it goes to training only, and no held-out number rests on it.
    """
    import pickle

    lab = pickle.load(open(data / "label.pickle", "rb"))
    rows = []
    for rec in lab:
        name = rec[0]
        cells = [(rec[i], rec[i + 1]) for i in range(1, len(rec), 2)]
        p = data / "Testing" / name
        if p.exists():
            rows.append((name, cells))
    seen: set = set()
    picked = []
    for name, cells in rows:
        key = tuple(d for _, d in cells)
        if key in seen:
            continue
        seen.add(key)
        picked.append((name, cells))
    step = max(1, len(picked) // keep)
    picked = picked[::step][:keep]
    n = {"train": 0, "val": 0}
    for name, cells in picked:
        pid = "ssdi-" + re.sub(r"\W+", "", Path(name).stem)
        img = Image.open(data / "Testing" / name).convert("RGB")
        lines = []
        for grp in (cells[:4], cells[4:8]):
            if not grp:
                continue
            x0 = min(b[0] for b, _ in grp)
            y0 = min(b[1] for b, _ in grp)
            x1 = max(b[2] for b, _ in grp)
            y1 = max(b[3] for b, _ in grp)
            pad = 0.08 * (y1 - y0)
            x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
            lines.append({"quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "text": None, "digits": "".join(str(d) for _, d in grp)})
        quads = [ln["quad"] for ln in lines]
        split = "val" if _is_val(pid, 10) else "train"
        truth = {
            "id": pid, "size": list(img.size), "lines": lines, "ignore": [], "window": _quad_window(quads), "tech": "seg7-real",
            "source": "ssdi", "wheel": False, "text_exact": False, "label_note": "dataset digit boxes unioned per row of four",
        }  # fmt: skip
        _write_pano(out, split, pid, img, truth)
        n[split] += 1
    print(f"ssdi: {n} of {len(rows)} frames -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["yuva", "zenodo", "yandex", "ssdi"])
    ap.add_argument("--data", required=True, help="the source's fetched directory (…/display/v1/<source>)")
    ap.add_argument("--split", default=str(Path(__file__).resolve().parents[1] / "data" / "display_real_split.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lines", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=191)
    a = ap.parse_args()
    if a.source == "zenodo":
        convert_zenodo(Path(a.data), Path(a.out), a.lines, a.seed)
    elif a.source == "yandex":
        convert_yandex(Path(a.data), Path(a.out))
    elif a.source == "ssdi":
        convert_ssdi(Path(a.data), Path(a.out))
    else:
        convert_yuva(Path(a.data), Path(a.split), Path(a.out))


if __name__ == "__main__":
    main()
