#!/usr/bin/env python3
"""Converts real display photo sets that ship digit boxes (Roboflow COCO exports, Kaggle YOLO exports) to detector pages.

    python3 -m gen.display_real_boxes --root DATA/real-display --out OUT [--eval DIR ...] [--sets rf_7seg_bhautik ...]

Per set, written to OUT/<set>/{train,val,dev}/{images,truth}/ in the layout `train.detect_data.load_display_records` reads: `lines` (one
quad per row of digit boxes, the union of the dataset's own boxes), `window` (the dataset's screen/display box when it has one, else the
union of the lines with a margin), `ignore` (printed unit labels; display windows that come with no digit boxes) and `source`.

Handling that matters for honest splits:
  * Roboflow exports hold augmented copies of one source photo (flips, crops, tints, added noise; the name differs only after `.rf.`).
    One copy per source is kept: the one with the least noise.
  * Photos are grouped by source before the split, not by file: video frames and numbered series (`frame_362`, `637_jpg`) fall into blocks
    of neighbouring numbers, so near-identical frames never straddle the held-out slice. About 12% of the groups of each set go to `dev`
    (never trained on); of the rest, 5% go to `val`.
  * Every picture is compared with the evaluation sets by SHA-256 and difference hash (9x8 grey). A match within --max-dist is dropped.

Nothing is read off an image: boxes are the datasets' own annotations. Digit identity is never used; only where the glyphs are.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

from PIL import Image

MAX_SIDE = 1600
DOTS = {".", "dot", "decimal"}
WINDOWS = {"screen", "display", "digital_thermometer"}
LABELS = {"kwh"}  # printed unit text beside the readout: real text, but not part of it
SETS = [
    "rf_7seg_bhautik", "rf_7seg_labmonitor", "rf_7seg_tmnsi", "rf_7seg_pocorc", "rf_meter_reader",
    "rf_digital_meter", "rf_thermometer", "kg_7seg_loclaurote", "kg_7seg_cramatsu",
]  # fmt: skip
HELD_OUT_PERCENT = 12
VAL_PERCENT = 5


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def source_base(name: str) -> str:
    """File name without extension and without the Roboflow augmentation suffix."""
    stem = re.sub(r"\.rf\.[0-9a-f]+$", "", Path(name).stem)
    return re.sub(r"_(jpe?g|png)$", "", stem, flags=re.I)


def group_of(base: str) -> str:
    """Neighbouring frames of a series share a group so they cannot straddle the held-out split."""
    m = re.fullmatch(r"(.*?frame_)(\d+)", base)
    if m:
        return f"{m.group(1)}{int(m.group(2)) // 25}"
    if re.fullmatch(r"\d+", base):
        return f"n{int(base) // 20}"
    m = re.fullmatch(r"(\d+)_\d+", base)
    if m:
        return f"s{m.group(1)}"
    return base


def rows_of(boxes: list[list[float]]) -> list[list[list[float]]]:
    """Digit boxes [x0, y0, x1, y1] -> readout rows: centres within 0.8 median heights, gaps under 3 heights."""
    hs = sorted(b[3] - b[1] for b in boxes)
    mh = hs[len(hs) // 2]
    rows: list[list[list[float]]] = []
    for b in sorted(boxes, key=lambda b: b[0]):
        cy = (b[1] + b[3]) / 2
        for r in rows:
            ry = sum((x[1] + x[3]) / 2 for x in r) / len(r)
            if abs(cy - ry) < 0.8 * mh and b[0] - max(x[2] for x in r) < 3.0 * mh:
                r.append(b)
                break
        else:
            rows.append([b])
    return rows


def build_truth(
    pid: str, size, source: str, glyphs: list[list[float]], dots: list[list[float]], windows: list[list[float]], labels: list[list[float]]
):
    lines = []
    if glyphs:
        rows = rows_of(glyphs)
        for r in rows:
            x0, y0, x1, y1 = min(b[0] for b in r), min(b[1] for b in r), max(b[2] for b in r), max(b[3] for b in r)
            h = y1 - y0
            for d in dots:  # a decimal point sits low and between digits; it belongs to the row it falls beside
                cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
                if x0 - h <= cx <= x1 + h and y0 <= cy <= y1 + 0.5 * h:
                    x0, x1, y1 = min(x0, d[0]), max(x1, d[2]), max(y1, d[3])
            pad = 0.08 * (y1 - y0)
            x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
            lines.append({"quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "text": None, "digits": ""})
    ignore = [list(b) for b in labels]
    if windows:
        win = list(max(windows, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))
        if not lines:  # a display box with no digit boxes: the readout is somewhere inside it, so no part of it may count as background
            ignore.append(list(win))
    elif lines:
        allp = [p for ln in lines for p in ln["quad"]]
        x0, y0, x1, y1 = min(p[0] for p in allp), min(p[1] for p in allp), max(p[0] for p in allp), max(p[1] for p in allp)
        hh = y1 - y0
        win = [x0 - 0.15 * hh, y0 - 0.25 * hh, x1 + 0.15 * hh, y1 + 0.25 * hh]
    else:
        return None
    return {
        "id": pid, "size": list(size), "lines": lines, "ignore": ignore, "window": win, "tech": "seg7-real", "source": source,
        "wheel": False, "text_exact": False, "label_note": "dataset boxes: digit boxes unioned per row; screen box as the window",
    }  # fmt: skip


def items_coco(root: Path):
    for sp in ("train", "valid", "test"):
        f = root / sp / "_annotations.coco.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        cats = {c["id"]: c["name"] for c in j["categories"]}
        anns: dict = {}
        for a in j["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        for im in j["images"]:
            boxes = [
                (cats[a["category_id"]], [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]])
                for a in anns.get(im["id"], [])
            ]
            yield root / sp / im["file_name"], boxes


def items_yolo(root: Path):
    ydirs = [d for d in root.rglob("labels") if d.is_dir()]
    names_for: dict = {}
    for y in root.rglob("data.yaml"):
        m = re.search(r"names:\s*\[(.*?)\]", y.read_text(), re.S)
        if m:
            names_for[y.parent] = [s.strip().strip("'\"") for s in m.group(1).split(",")]
    allnames = next(iter(names_for.values()), [])
    for ld in sorted(ydirs):
        imgdir = ld.parent / "images"
        for lf in sorted(ld.glob("*.txt")):
            img = next((p for p in imgdir.glob(lf.stem + ".*")), None)
            if img is None:
                continue
            with Image.open(img) as im:
                w, h = im.size
            boxes = []
            for ln in lf.read_text().split("\n"):
                p = ln.split()
                if len(p) < 5:
                    continue
                c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
                boxes.append(
                    (
                        allnames[c] if c < len(allnames) else str(c),
                        [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
                    )
                )
            yield img, boxes


def noise_sigma(path: Path) -> float:
    """Immerkaer's fast noise estimate (3x3 Laplacian difference), to tell the clean copy of a source photo from its noised ones."""
    import numpy as np

    with Image.open(path) as im:
        im = im.convert("L")
        im.thumbnail((800, 800))
        g = np.asarray(im, dtype=np.float32)
    lap = (
        g[:-2, :-2]
        - 2 * g[:-2, 1:-1]
        + g[:-2, 2:]
        - 2 * g[1:-1, :-2]
        + 4 * g[1:-1, 1:-1]
        - 2 * g[1:-1, 2:]
        + g[2:, :-2]
        - 2 * g[2:, 1:-1]
        + g[2:, 2:]
    )
    return float(np.abs(lap).sum() * (np.pi / 2) ** 0.5 / (6 * lap.size))


def load_overlap():
    spec = importlib.util.spec_from_file_location(
        "display_real_overlap", Path(__file__).resolve().parents[1] / "datasets" / "display_real_overlap.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", nargs="*", default=[])
    ap.add_argument("--max-dist", type=int, default=6)
    ap.add_argument("--sets", nargs="*", default=SETS)
    a = ap.parse_args()
    ov = load_overlap()
    ev = ov.files(a.eval) if a.eval else []
    ev_sha = {hashlib.sha256(p.read_bytes()).hexdigest() for p in ev}
    ev_dh = np.array([ov.dhash(p) for p in ev], dtype=np.uint64) if ev else np.zeros(0, dtype=np.uint64)
    report: dict = {}
    for s in a.sets:
        root, out = Path(a.root) / s, Path(a.out) / s
        gen = items_coco(root) if s.startswith("rf_") else items_yolo(root)
        copies: dict = {}
        for path, boxes in gen:  # a source photo may appear several times (augmented copies): keep the one with the least added noise
            copies.setdefault(source_base(path.name), []).append((path, boxes))
        n = {"train": 0, "val": 0, "dev": 0, "dup_copies": 0, "eval_match": 0, "no_boxes": 0}
        groups = {"train": set(), "val": set(), "dev": set()}
        for base, cands in copies.items():
            n["dup_copies"] += len(cands) - 1
            path, boxes = min(cands, key=lambda c: noise_sigma(c[0])) if len(cands) > 1 else cands[0]
            if ev:
                if hashlib.sha256(path.read_bytes()).hexdigest() in ev_sha:
                    n["eval_match"] += 1
                    continue
                d = np.array([bin(int(v)).count("1") for v in (ev_dh ^ np.uint64(ov.dhash(path)))])
                if d.min() <= a.max_dist:
                    n["eval_match"] += 1
                    continue
            g = group_of(base)
            split = "dev" if _h(f"{s}:{g}") % 100 < HELD_OUT_PERCENT else ("val" if _h(f"{s}:v:{g}") % 100 < VAL_PERCENT else "train")
            img = Image.open(path).convert("RGB")
            sc = min(1.0, MAX_SIDE / max(img.size))
            if sc < 1:
                img = img.resize((round(img.width * sc), round(img.height * sc)), Image.LANCZOS)
            sc = img.width / Image.open(path).width
            glyphs, dots, wins, labs = [], [], [], []
            for name, b in boxes:
                b = [v * sc for v in b]
                if name in WINDOWS:
                    wins.append(b)
                elif name in DOTS:
                    dots.append(b)
                elif name in LABELS:
                    labs.append(b)
                else:
                    glyphs.append(b)
            pid = f"{s}-{base}"[:120]
            t = build_truth(pid, img.size, s, glyphs, dots, wins, labs)
            if t is None:
                n["no_boxes"] += 1
                continue
            (out / split / "images").mkdir(parents=True, exist_ok=True)
            (out / split / "truth").mkdir(parents=True, exist_ok=True)
            img.save(out / split / "images" / f"{pid}.png")
            (out / split / "truth" / f"{pid}.json").write_text(json.dumps(t), encoding="utf-8")
            n[split] += 1
            groups[split].add(g)
        n["groups"] = {k: len(v) for k, v in groups.items()}
        report[s] = n
        print(s, json.dumps(n), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "convert_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
