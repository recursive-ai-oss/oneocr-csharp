#!/usr/bin/env python3
"""Line crops with text from real display photo sets that label their glyphs (digit boxes, and a decimal-point class where there is one).

    python3 -m gen.display_real_lines --root DATA/real-display --pages PAGES --out OUT [--sets ...]

The text of a crop is spelled by the dataset's own boxes: glyphs of one row, left to right, with a '.' where the set labels a decimal point
inside the row. Nothing is read off an image. Rows are dropped, not repaired, when the labels are not a trustworthy spelling:
  * a class that does not name a glyph (Roboflow "digit", the Kaggle class "66"), or a glyph box that overlaps another one;
  * a row whose set has no decimal-point class, when `--need-dot-class` is on (a visible point would be missing from the text).
The photos are the ones the detector conversion (`gen.display_real_boxes`, its output given as --pages) kept, in its split: `dev` photos are
never trained on and make the crop dev set. Evaluation photos were removed there already (hash and difference hash). Crops follow the page
reader's rule (a line is cut with 0.25 of its height above and below and 0.5 at each end), written at their own size as gray PNG.

OUT/{train,val,dev}/images/<id>.png and labels.jsonl (`id`, `text`, `src`, `device` = the source set, used to balance sources).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import re
import statistics
from pathlib import Path

from PIL import Image

from data import charset as cs

GLYPH = {str(d): str(d) for d in range(10)}
GLYPH.update({f"digit_{d}": str(d) for d in range(10)})
GLYPH.update({"zero": "0", "-": "-", "colon": ":", "alpha_A": "A", "alpha_C": "C", "alpha_E": "E", "alpha_F": "F", "alpha_L": "L",
              "alpha_P": "P", "alpha_U": "U", "alpha_d": "d", "alpha_n": "n"})  # fmt: skip
DOT = {".", "dot", "decimal"}
IGNORED = {"<placeholder>", "7-segment-display", "screen", "display", "digits-alphabets-colon", "kwh", "readings", "digital_thermometer", "thermometer"}
HAS_DOT_CLASS = {"rf_7seg_bhautik", "rf_7seg_labmonitor", "rf_7seg_pocorc", "rf_7seg_tmnsi"}
MIN_HEIGHT_FRACTION, VERTICAL_MARGIN, HORIZONTAL_MARGIN = 0.85, 0.25, 0.5  # the page reader's crop rule
SETS = [
    "rf_7seg_bhautik",
    "rf_7seg_labmonitor",
    "rf_7seg_tmnsi",
    "rf_7seg_pocorc",
    "rf_meter_reader",
    "kg_7seg_loclaurote",
    "kg_7seg_cramatsu",
]


def source_base(name: str) -> str:
    stem = re.sub(r"\.rf\.[0-9a-f]+$", "", Path(name).stem)
    return re.sub(r"_(jpe?g|png)$", "", stem, flags=re.I)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def rows_of(items: list[tuple[str, list[float]]]) -> list[list[tuple[str, list[float]]]]:
    """Glyph boxes -> rows. A glyph joins a row when its centre is within half the row's median height of the row's mean centre, its height is
    within 0.6-1.67x of the row's, and the gap to the row's right end is under two row heights. The test is relative to the row, not the photo:
    a photo with two readouts at different scales (a price and a weight, a large value and a small one) must give two rows, not one string."""
    rows: list[list[tuple[str, list[float]]]] = []
    for it in sorted(items, key=lambda it: it[1][0]):
        b = it[1]
        cy, h = (b[1] + b[3]) / 2, b[3] - b[1]
        for r in rows:
            ry = sum((x[1][1] + x[1][3]) / 2 for x in r) / len(r)
            rh = statistics.median(x[1][3] - x[1][1] for x in r)
            if abs(cy - ry) < 0.5 * rh and 0.6 <= h / rh <= 1.67 and b[0] - max(x[1][2] for x in r) < 2.0 * rh:
                r.append(it)
                break
        else:
            rows.append([it])
    return rows


def spell(items: list[tuple[str, list[float]]], dots: list[list[float]]):
    """[(text, box)] for every trustworthy row of one photo."""
    out = []
    if not items:
        return out
    typical = statistics.median(b[3] - b[1] for _, b in items)
    for r in rows_of(items):
        boxes = [b for _, b in r]
        if any(iou(boxes[i], boxes[j]) > 0.4 for i in range(len(boxes)) for j in range(i + 1, len(boxes))):
            continue
        x0, y0, x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)
        h = y1 - y0
        if h < 0.5 * typical or h > 2.0 * typical:
            continue
        seq = list(r)
        bad = False
        for d in dots:
            cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
            if x0 - 0.2 * h <= cx <= x1 + 0.2 * h and y0 <= cy <= y1 + 0.5 * h:
                # a dot beside the row must fall between two glyphs (or after the last); one beyond the ends leaves the spelling unknown
                if cx < x0 or cx > x1:
                    bad = True
                    break
                seq.append((".", list(d)))
                y1 = max(y1, d[3])
        if bad:
            continue
        seq.sort(key=lambda it: (it[1][0] + it[1][2]) / 2)
        text = "".join(c for c, _ in seq)
        if seq[0][0] == "." or seq[-1][0] == "." or ".." in text:
            continue
        out.append((text, (x0, y0, x1, y1), typical))
    return out


def crop_box(
    g: Image.Image, box, typical: float, vmargin: float = VERTICAL_MARGIN, hmargin: float = HORIZONTAL_MARGIN, dx: float = 0.0, dy: float = 0.0
):
    """The page reader's crop of a row (defaults), or a variant of it: other margins and a small shift, in row heights."""
    x0, y0, x1, y1 = box
    eff = max(y1 - y0, MIN_HEIGHT_FRACTION * typical)
    cy, half, m = (y0 + y1) / 2 + dy * eff, eff * (0.5 + vmargin), eff * hmargin
    x0, x1 = x0 + dx * eff, x1 + dx * eff
    b = (max(0, int(x0 - m)), max(0, int(cy - half)), min(g.width, int(x1 + m) + 1), min(g.height, int(cy + half) + 1))
    return b if b[2] - b[0] >= 8 and b[3] - b[1] >= 8 else None


def variant_box(g: Image.Image, box, typical: float, key: str):
    """A crop of the same row as the page reader might cut it: engine strips hug the ink (little margin above and below, sometimes none) while the
    dataset boxes are looser than ink, and ends vary. Margins and shift are drawn from the row's id, so a rebuild gives the same crops."""
    r = random.Random(int(hashlib.sha1(key.encode()).hexdigest()[:12], 16))
    for _ in range(8):
        cb = crop_box(g, box, typical, r.uniform(-0.03, 0.35), r.uniform(0.1, 0.6), r.uniform(-0.05, 0.05), r.uniform(-0.04, 0.04))
        if cb:
            return cb
    return crop_box(g, box, typical)


def coco_class_names(categories: list[dict]) -> dict[int, str]:
    """category id -> glyph class name of a Roboflow COCO export.

    Id 0 is the project's placeholder category. The names of the others are listed in the order the author typed them, but the annotations'
    ids follow the class list sorted by name (the order of the YOLO export of the same project): in sets whose listing is not already sorted
    ('.' after the digits, '-' after them) every digit read one too high on the photos. The sorted order is applied, which leaves a listing
    that is already sorted (the tmnsi set) unchanged. `--class-order listed` restores the listing, for the before/after comparison.
    """
    real = [c for c in sorted(categories, key=lambda c: c["id"]) if c["id"] != 0]
    names = [c["name"] for c in real]
    if CLASS_ORDER == "sorted":
        names = sorted(names)
    return {c["id"]: n for c, n in zip(real, names, strict=True)} | {0: "<placeholder>"}


CLASS_ORDER = "sorted"


def items_coco(root: Path):
    for sp in ("train", "valid", "test"):
        f = root / sp / "_annotations.coco.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        cats = coco_class_names(j["categories"])
        anns: dict = {}
        for a in j["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        for im in j["images"]:
            yield (
                root / sp / im["file_name"],
                [
                    (cats[a["category_id"]], [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]])
                    for a in anns.get(im["id"], [])
                ],
            )


def items_yolo(root: Path):
    names_for = {}
    for y in root.rglob("data.yaml"):
        m = re.search(r"names:\s*\[(.*?)\]", y.read_text(), re.S)
        if m:
            names_for[y.parent] = [s.strip().strip("'\"") for s in m.group(1).split(",")]
    names = next(iter(names_for.values()), [])
    for ld in sorted(d for d in root.rglob("labels") if d.is_dir()):
        for lf in sorted(ld.glob("*.txt")):
            img = next(iter((ld.parent / "images").glob(lf.stem + ".*")), None)
            if img is None:
                continue
            with Image.open(img) as im:
                w, h = im.size
            boxes = []
            for ln in lf.read_text().split("\n"):
                p = ln.split()
                if len(p) >= 5:
                    c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
                    boxes.append(
                        (
                            names[c] if c < len(names) else str(c),
                            [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
                        )
                    )
            yield img, boxes


def noise_sigma(path: Path) -> float:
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


def write(out: Path, split: str, rid: str, g: Image.Image, box, text: str, src: str, rows: dict) -> None:
    (out / split / "images").mkdir(parents=True, exist_ok=True)
    g.crop(box).save(out / split / "images" / f"{rid}.png")
    rows.setdefault(split, []).append({"id": rid, "text": text, "src": src, "device": src})


def kept_ids(pages: Path, s: str) -> dict[str, str]:
    """base name -> split of the photos the detector conversion kept."""
    got = {}
    for sp in ("train", "val", "dev"):
        for t in (pages / s / sp / "truth").glob("*.json"):
            got[t.stem[len(s) + 1 :]] = sp
    return got


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="*", default=SETS)
    ap.add_argument("--need-dot-class", type=int, default=1)
    ap.add_argument("--ssdi", action="store_true")
    ap.add_argument("--class-order", choices=["sorted", "listed"], default="sorted")
    ap.add_argument("--variants", type=int, default=0, help="extra crops per train row with other margins and a small shift")
    ap.add_argument("--keep-from", help="an earlier build: rows of sets without a point class are kept only if it kept them")
    a = ap.parse_args()
    global CLASS_ORDER
    CLASS_ORDER = a.class_order
    charset = set(cs.load(Path(__file__).resolve().parents[1] / "data/charset-v1.txt"))
    out = Path(a.out)
    report: dict = {}
    rows: dict = {}
    earlier: set = set()
    if a.keep_from:
        for sp in ("train", "val", "dev"):
            f = Path(a.keep_from) / sp / "labels.jsonl"
            earlier |= {json.loads(ln)["id"] for ln in f.read_text(encoding="utf-8").splitlines() if ln} if f.exists() else set()
    for s in a.sets:
        root = Path(a.root) / s
        keep = kept_ids(Path(a.pages), s)
        gen = items_coco(root) if s.startswith("rf_") else items_yolo(root)
        copies: dict = {}
        for path, boxes in gen:
            b = source_base(path.name)
            if b in keep or f"{s}-{b}"[:120][len(s) + 1 :] in keep:
                copies.setdefault(b, []).append((path, boxes))
        n = {"photos": 0, "rows": 0, "kept": 0, "dropped_class": 0, "dropped_dot_class": 0, "dropped_other": 0}
        for base, cands in sorted(copies.items()):
            path, boxes = min(cands, key=lambda c: noise_sigma(c[0])) if len(cands) > 1 else cands[0]
            split = keep.get(base) or keep[f"{s}-{base}"[:120][len(s) + 1 :]]
            glyphs, dots = [], []
            for name, b in boxes:
                if name in IGNORED:
                    continue
                if name in DOT:
                    dots.append(b)
                elif name in GLYPH:
                    glyphs.append((GLYPH[name], b))
                else:
                    glyphs.append(("?", b))  # a box of unknown identity stays in the row so that the row is dropped, not mis-spelled
            n["photos"] += 1
            sp = spell(glyphs, dots)
            with Image.open(path) as im:
                g = im.convert("L")
            for k, (text, box, typ) in enumerate(sp):
                n["rows"] += 1
                if "?" in text:
                    n["dropped_class"] += 1
                    continue
                if a.need_dot_class and s not in HAS_DOT_CLASS:
                    n["dropped_dot_class"] += 1
                    continue
                if any(c not in charset for c in text):
                    n["dropped_other"] += 1
                    continue
                cb = crop_box(g, box, typ)
                if cb is None:
                    n["dropped_other"] += 1
                    continue
                rid = hashlib.sha1(f"{s}:{base}:{k}".encode()).hexdigest()[:10]
                if s not in HAS_DOT_CLASS and f"{s}-{rid}" not in earlier:
                    # a keep/drop made before (dotfilter): the picture shows a point the set has no class for
                    n["dropped_dot_filter"] = n.get("dropped_dot_filter", 0) + 1
                    continue
                write(out, split, f"{s}-{rid}", g, cb, text, s, rows)
                n["kept"] += 1
                if split == "train":
                    for v in range(a.variants):
                        write(out, "train", f"{s}-{rid}-v{v}", g, variant_box(g, box, typ, f"{s}-{rid}-v{v}"), text, s, rows)
                    if "." in text:  # the rows that carry a decimal point also go into a pack of their own, to be drawn more often
                        for v in range(-1, a.variants):
                            vb = cb if v < 0 else variant_box(g, box, typ, f"{s}-{rid}-v{v}")
                            write(out, "train_dot", f"{s}-{rid}" + ("" if v < 0 else f"-v{v}"), g, vb, text, s, rows)
        report[s] = n
        print(s, json.dumps(n), flush=True)
    if a.ssdi:
        report["ssdi"] = ssdi(Path(a.root) / "ssdi", out, rows, charset)
    for split, rs in rows.items():
        (out / split / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    report["totals"] = {sp: len(rs) for sp, rs in rows.items()}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(report["totals"])


def ssdi(root: Path, out: Path, rows: dict, charset: set) -> dict:
    """SSDI frames: two rows of four digits per frame, the boxes and digits of its label file. One scene, so only the last quarter of the
    frames is held out (dev) and the rest is capped when mixed in."""
    labels = pickle.load(open(root / "label.pickle", "rb"))
    n = {"frames": 0, "kept": 0}
    for fi, rec in enumerate(labels):
        name, rest = rec[0], rec[1:]
        glyphs = [(str(rest[i + 1]), [float(v) for v in rest[i]]) for i in range(0, len(rest), 2)]
        sp = spell(glyphs, [])
        split = "dev" if fi >= int(len(labels) * 0.75) else "train"
        with Image.open(root / "Testing" / name) as im:
            g = im.convert("L")
        n["frames"] += 1
        for k, (text, box, typ) in enumerate(sp):
            cb = crop_box(g, box, typ)
            if cb and all(c in charset for c in text):
                write(out, split, f"ssdi-{fi:03d}-{k}", g, cb, text, "ssdi", rows)
                n["kept"] += 1
    print("ssdi", n)
    return n


if __name__ == "__main__":
    main()
