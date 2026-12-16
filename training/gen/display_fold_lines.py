#!/usr/bin/env python3
"""Per-fold line data for the display recognizer, so that a fold's model never sees its fold's photographs or their near-duplicates.

    python -m gen.display_fold_lines --pool POOL --folds display_pool_folds.json --dump DUMP.json --lines LINES3 --root REAL_DISPLAY --out OUT

The recognizer reads lines that a display refiner found, so its training lines must look like those: loose, uneven margins and ends that
sit a little inside or outside the readout. For every photograph of the pool whose truth carries text (and, through the digit boxes of
the real display sets, for the pool photographs of those sets) this cuts

  * crops of the truth box and of the *fold refiner's own found line* matched to it (IoU >= 0.3), each several times with random side and
    top margins and random end shifts; the text is the truth line's text (labels shipped with the photographs, never read off an image);
  * the existing crops of the real display sets (`display_real_lines`) of the pool's own dev photographs, with the fold of their photograph.

Output, per fold F in 0..3 and `all` (all photographs, for the candidate):
  OUT/f{F}/pool/        crops of the pool photographs of the *other* folds (truth boxes and found lines, with jitter)
  OUT/f{F}/pooldev/     crops of the other folds' dev photographs of the real display sets (digit-box text)
  OUT/f{F}/real/        the training rows of the real display sets minus rows whose source photograph (or a copy of it) is a near-duplicate
                        (dhash distance <= `near_duplicate_bits` of the folds file) of any photograph of fold F
  OUT/f{F}/real_dot/    the same for the decimal-point pack
  OUT/report.json       counts, and how many training rows each fold lost
Each directory has `images` (a link to the shared crops) and `labels.jsonl` (id, text, src, device).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from pathlib import Path

from PIL import Image

from gen.display_pool_folds import dhash
from gen.display_real_lines import SETS, items_coco, items_yolo, source_base


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def quad_box(q) -> list[float]:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]


def jitter_crop(img: Image.Image, b, rnd: random.Random) -> Image.Image | None:
    """A crop of box b with the margins the page reader's crop may leave around a found line (any of ~0.1-0.8 of the height at the ends,
    0-0.35 above and below) and ends that sit up to 0.15 of the height inside or outside the readout."""
    h = max(1.0, b[3] - b[1])
    x0 = b[0] - rnd.uniform(0.1, 0.8) * h + rnd.uniform(-0.15, 0.15) * h
    x1 = b[2] + rnd.uniform(0.1, 0.8) * h + rnd.uniform(-0.15, 0.15) * h
    y0 = b[1] - rnd.uniform(0.0, 0.35) * h
    y1 = b[3] + rnd.uniform(0.0, 0.35) * h
    box = (int(max(0, x0)), int(max(0, y0)), int(min(img.width, x1)), int(min(img.height, y1)))
    if box[2] - box[0] < 6 or box[3] - box[1] < 6:
        return None
    return img.crop(box)


def hamming_min(h: int, others: list[int]) -> int:
    return min(((h ^ o).bit_count() for o in others), default=64)


def write_labels(d: Path, images: Path, rows: list[dict]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    link = d / "images"
    if link.is_symlink() or link.exists():
        link.unlink() if link.is_symlink() else shutil.rmtree(link)
    link.symlink_to(images.resolve())
    (d / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--lines", required=True, help="real-display-lines build with train/train_dot/dev")
    ap.add_argument("--root", required=True, help="the raw real display sets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--copies", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261215)
    a = ap.parse_args()
    pool, out, lines3 = Path(a.pool), Path(a.out), Path(a.lines)
    folds = json.loads(Path(a.folds).read_text())
    bits = int(folds["near_duplicate_bits"])
    photos = folds["photos"]
    dump = json.loads(Path(a.dump).read_text())
    report: dict = {"near_duplicate_bits": bits}
    rnd = random.Random(a.seed)

    # ---- crops of pool photographs whose truth carries text: truth box and the fold refiner's found line, jittered
    crops = out / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    pool_rows: list[dict] = []
    for pid, info in sorted(photos.items()):
        tf = pool / "truth" / f"{pid}.json"
        if not tf.exists() or pid not in dump:
            continue
        t = json.loads(tf.read_text())
        texts = [ln.get("text") for ln in t["lines"]]
        if not any(texts):
            continue
        d = dump[pid]
        found = d["lines"].get("oofref", [])
        img = Image.open(pool / "pages" / t["image"]).convert("L")
        for i, text in enumerate(texts):
            text = "".join((text or "").split())
            if not text:
                continue
            tb = d["truth"][i]
            fi = max(range(len(found)), key=lambda j: iou(tb, found[j]), default=None)
            fb = found[fi] if fi is not None and iou(tb, found[fi]) >= 0.3 else None
            for c in range(a.copies):
                src = fb if (fb is not None and c % 2 == 1) else tb
                cr = jitter_crop(img, src, rnd)
                if cr is None:
                    continue
                rid = f"pool-{pid}-{i}-{c}"
                cr.save(crops / f"{rid}.png")
                pool_rows.append({"id": rid, "text": text, "src": f"pool:{info['source']}", "device": info["source"],
                                  "fold": info["fold"], "photo": pid, "style": "found" if src is fb else "truth"})  # fmt: skip
    report["pool_text_crops"] = len(pool_rows)

    # ---- the real display sets: which photograph each crop row came from (the row id hashes set, photo base and row number)
    row_photo: dict[str, list[int]] = {}
    for s in SETS:
        root = Path(a.root) / s
        gen = items_coco(root) if s.startswith("rf_") else items_yolo(root)
        by_base: dict[str, list[int]] = {}
        for path, _ in gen:
            by_base.setdefault(source_base(path.name), []).append(dhash(path))
        for base, hs in by_base.items():
            for k in range(60):
                row_photo[f"{s}-{hashlib.sha1(f'{s}:{base}:{k}'.encode()).hexdigest()[:10]}"] = hs
    report["real_rows_with_photo"] = len(row_photo)

    fold_hash: dict[int, list[int]] = {f: [] for f in range(4)}
    for info in photos.values():
        fold_hash[info["fold"]].append(int(info["dhash"], 16))

    def rows_of(split: str) -> list[dict]:
        f = lines3 / split / "labels.jsonl"
        return [json.loads(ln) for ln in f.read_text(encoding="utf-8").splitlines() if ln]

    def base_id(rid: str) -> str:
        return re.sub(r"-v\d+$", "", rid)

    # pool dev photographs of the real sets: row id -> fold, through the same hash
    dev_fold: dict[str, int] = {}
    for pid, info in photos.items():
        if info["pool"] != "dev2" or info["source"] not in SETS:
            continue
        s = info["source"]
        base = pid[len("dev2__") + len(s) + 1 :]
        for k in range(60):
            dev_fold[f"{s}-{hashlib.sha1(f'{s}:{base}:{k}'.encode()).hexdigest()[:10]}"] = info["fold"]
    dev_rows = rows_of("dev")
    dev_known = [r for r in dev_rows if r["id"] in dev_fold]
    report["dev_rows"] = {"all": len(dev_rows), "in_pool": len(dev_known)}

    train, train_dot = rows_of("train"), rows_of("train_dot")
    report["folds"] = {}
    for key in [0, 1, 2, 3, "all"]:
        name = f"f{key}"
        hold = [] if key == "all" else fold_hash[key]
        excl = {"train": 0, "train_dot": 0, "unknown": 0}

        def keep(rows: list[dict], which: str) -> list[dict]:
            kept = []
            for r in rows:
                hs = row_photo.get(base_id(r["id"]))
                if hs is None:
                    excl["unknown"] += 1
                elif hold and hamming_min_any(hs, hold) <= bits:
                    excl[which] += 1
                    continue
                kept.append(r)
            return kept

        write_labels(out / name / "real", lines3 / "train" / "images", keep(train, "train"))
        write_labels(out / name / "real_dot", lines3 / "train_dot" / "images", keep(train_dot, "train_dot"))
        write_labels(out / name / "pool", crops, [r for r in pool_rows if key == "all" or r["fold"] != key])
        write_labels(out / name / "pooldev", lines3 / "dev" / "images", [r for r in dev_known if key == "all" or dev_fold[r["id"]] != key])
        report["folds"][name] = {
            "real_rows_dropped_as_near_duplicates": excl["train"], "real_dot_rows_dropped": excl["train_dot"],
            "rows_without_photo_link_kept": excl["unknown"],
            "pool_text_crops": sum(1 for r in pool_rows if key == "all" or r["fold"] != key),
            "pooldev_rows": sum(1 for r in dev_known if key == "all" or dev_fold[r["id"]] != key),
        }  # fmt: skip
        print(name, json.dumps(report["folds"][name]), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def hamming_min_any(hs: list[int], others: list[int]) -> int:
    return min(hamming_min(h, others) for h in hs)


if __name__ == "__main__":
    main()
