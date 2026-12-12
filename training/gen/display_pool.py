#!/usr/bin/env python3
"""Assembles the display training pool from converted sources.

    python3 -m gen.display_pool --ai AI_POOL --agree agree.jsonl --yuva YUVA_OUT --zenodo ZEN_OUT --out POOL

Inputs are the converters' outputs (gen.display_real, label.seg7_aiboxes). Generated-photo lines pass only if both the open-weight
model's keep check (already applied by label.seg7_aiboxes) and our own recognizer's agreement (label.seg7_engine_agree) hold. A generated
sheet goes wholly to train or to val (5%, by a hash of the sheet id), so crops of one sheet never straddle the split. Output:

    POOL/detector/{train,val}/{images,truth}      display-panel format (train.detect_data.load_display_records)
    POOL/recognizer/{train,val}/{images,labels.jsonl}   48 px grey line crops
    POOL/pool.json                                counts per source and role

Real photos that the split file reserves for evaluation never reach this directory: the converters already left them out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def is_val(sheet: str) -> bool:
    return int(hashlib.sha256(f"display-pool:{sheet}".encode()).hexdigest(), 16) % 20 == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai", required=True)
    ap.add_argument("--agree", required=True)
    ap.add_argument("--yuva")
    ap.add_argument("--zenodo")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    counts: dict = {"detector": {}, "recognizer": {}}
    by_dev: dict = {"detector": {}, "recognizer": {}}

    def put_det(src_img: Path, src_truth: Path, split: str, source: str):
        d = out / "detector" / split
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "truth").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_img, d / "images" / src_img.name)
        shutil.copy2(src_truth, d / "truth" / src_truth.name)
        counts["detector"].setdefault(source, {}).setdefault(split, 0)
        counts["detector"][source][split] += 1

    rec_rows: dict[str, list] = {"train": [], "val": []}

    def put_rec(row: dict, src_img: Path, split: str, source: str):
        d = out / "recognizer" / split / "images"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_img, d / src_img.name)
        rec_rows[split].append(row)
        counts["recognizer"].setdefault(source, {}).setdefault(split, 0)
        counts["recognizer"][source][split] += 1

    agree = {r["id"]: r["agree"] for r in map(json.loads, Path(a.agree).read_text().splitlines()) if r}
    ai = Path(a.ai)
    labels = {r["id"]: r for r in map(json.loads, (ai / "lines/labels.jsonl").read_text().splitlines()) if r}
    # detector: every cell that passed the keep check and the verified box (a wrong digit does not hurt a box);
    # recognizer: only cells that also agree with our own recognizer
    for cid in sorted(labels):
        split = "val" if is_val(cid.split("-")[1]) else "train"
        dev = labels[cid]["device"]
        put_det(ai / "panels/images" / f"{cid}.png", ai / "panels/truth" / f"{cid}.json", split, "ai_generated_photo")
        by_dev["detector"][dev] = by_dev["detector"].get(dev, 0) + 1
        # blood-pressure readouts are left out of the recognizer: many displays draw slash glyphs between the values, which the intended
        # string (values separated by a space) does not contain, so the line text would be wrong there
        if agree.get(cid) and dev != "blood pressure monitor":
            put_rec(labels[cid], ai / "lines/images" / f"{cid}.png", split, "ai_generated_photo")
            by_dev["recognizer"][dev] = by_dev["recognizer"].get(dev, 0) + 1
    if a.yuva:
        for split in ("train", "val"):
            for t in sorted((Path(a.yuva) / split / "truth").glob("*.json")):
                put_det(Path(a.yuva) / split / "images" / f"{t.stem}.png", t, split, "yuva_eb")
    if a.zenodo:
        z = Path(a.zenodo)
        for r in map(json.loads, (z / "labels.jsonl").read_text().splitlines()):
            if r:
                put_rec(
                    r | {"vis": r["text"]}, z / "images" / f"{r['id']}.png", "val" if is_val(r["id"]) else "train", "zenodo_meter_digits"
                )
    for split, rows in rec_rows.items():
        d = out / "recognizer" / split
        d.mkdir(parents=True, exist_ok=True)
        (d / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    counts["ai_by_device_class"] = by_dev
    (out / "pool.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
