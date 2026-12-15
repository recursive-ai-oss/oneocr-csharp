#!/usr/bin/env python3
"""MIDV-2020 photos (CC BY-SA 2.5): phone photos of printed mock identity documents with the dataset's own document quadrilaterals,
cut into the array format of `gen.outline_scene` for the document outline model.

Licence: the dataset's licence file reads "This work is licensed under the Creative Commons Attribution-ShareAlike 2.5 Generic License"
(https://zenodo.org/records/18786808). The generated faces come from Generated Photos (https://generated.photos/), whose attribution the
licence file asks for in derivative works. Citation: Bulatov et al., "MIDV-2020: A Comprehensive Benchmark Dataset for Identity Document
Analysis", Computer Optics 46(2), 2022, doi:10.18287/2412-6179-CO-1006. The labels are the dataset's own quads; nothing is labelled by us.

    python3 outline_midv.py fetch [--root DIR]
    uv run python datasets/outline_midv.py make --root DIR --out OUT [--exclude-hashes FILE] [--samples DIR]

Splitting is by document type. The types alb_id, fin_id and grc_passport belong to a real-photo evaluation set and are skipped entirely (photos,
clips, scans, templates). One more type (`--dev-type`, default svk_id) is a development slice that is never trained on; the other six train.
A photo whose SHA-256 is in `--exclude-hashes` is skipped too.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

LONG = 288
HELD_OUT_TYPES = {"alb_id", "fin_id", "grc_passport"}


def cmd_fetch(a) -> None:
    m = c.load_manifest("midv2020")
    root = c.data_root(a.root) / "midv2020" / m["version"]
    arc = m["archives"]["photo"]
    dest = root / "photo.tar"
    c.download(arc["url"], dest, arc["size"], None)
    import hashlib as h

    md5 = h.md5()
    with open(dest, "rb") as f:
        while chunk := f.read(1 << 22):
            md5.update(chunk)
    if md5.hexdigest() != arc["md5"]:
        raise SystemExit(f"md5 mismatch: {md5.hexdigest()}")
    sha = c.sha256_file(dest)
    (root / "SHA256.json").write_text(json.dumps({"photo.tar": sha, "bytes": dest.stat().st_size}, indent=1))
    c.log(f"photo.tar md5 ok, sha256 {sha}")


def _quad(entry) -> list[list[float]] | None:
    for r in entry.get("regions", []):
        if r.get("region_attributes", {}).get("field_name") == "doc_quad":
            s = r["shape_attributes"]
            return [[float(x), float(y)] for x, y in zip(s["all_points_x"], s["all_points_y"], strict=True)]
    return None


def cmd_make(a) -> None:
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps

    m = c.load_manifest("midv2020")
    arc = c.data_root(a.root) / "midv2020" / m["version"] / "photo.tar"
    banned = set(Path(a.exclude_hashes).read_text().split()) if a.exclude_hashes else set()
    quads: dict[str, list] = {}
    out = {"train": [], "dev": []}
    skipped = {"held_out_type": 0, "hash": 0, "no_quad": 0}
    transposed = 0
    samples = Path(a.samples) if a.samples else None
    if samples:
        samples.mkdir(parents=True, exist_ok=True)
    with tarfile.open(arc, "r") as tf:
        for member in tf:
            if not member.isfile():
                continue
            parts = member.name.split("/")
            if parts[0] == "annotations":
                code = parts[1][: -len(".json")]
                meta = json.loads(tf.extractfile(member).read())["_via_img_metadata"]
                for e in meta.values():
                    quads[f"{code}/{e['filename']}"] = _quad(e)
                continue
            if parts[0] != "images" or len(parts) != 3:
                continue
            code, fn = parts[1], parts[2]
            if code in HELD_OUT_TYPES:
                skipped["held_out_type"] += 1
                continue
            raw = tf.extractfile(member).read()
            if hashlib.sha256(raw).hexdigest() in banned:
                skipped["hash"] += 1
                continue
            q = quads.get(f"{code}/{fn}")
            if q is None or len(q) != 4:
                skipped["no_quad"] += 1
                continue
            im = Image.open(io.BytesIO(raw))
            W0, H0 = im.size
            qa = np.array(q, dtype=np.float64)
            if qa[:, 0].max() > W0 + 2 or qa[:, 1].max() > H0 + 2:
                # annotated in the EXIF-upright frame
                im = ImageOps.exif_transpose(im)
                transposed += 1
                W0, H0 = im.size
            im = im.convert("RGB")
            s = LONG / max(W0, H0)
            w, h = max(1, round(W0 * s)), max(1, round(H0 * s))
            im = im.resize((w, h), Image.LANCZOS)
            arr = np.full((LONG, LONG, 3), 128, dtype=np.uint8)
            arr[:h, :w] = np.asarray(im)
            area = 0.5 * abs(np.dot(qa[:, 0], np.roll(qa[:, 1], -1)) - np.dot(qa[:, 1], np.roll(qa[:, 0], -1))) / (W0 * H0)
            split = "dev" if code == a.dev_type else "train"
            pres = 1.0 if 0.02 <= area < 0.9 else 0.0
            number = int(fn.split(".")[0])
            out[split].append((arr, (qa / np.array([W0, H0])).astype(np.float32), {
                "scene": "real", "source": "midv2020-photo", "doc_kind": code, "photo": number, "size": [w, h],
                "presence": pres, "area": round(float(area), 4), "visible": round(float(area), 4)}))  # fmt: skip
            if samples and number % 17 == 0:
                big = Image.fromarray(arr[:h, :w]).resize((w * 2, h * 2))
                ImageDraw.Draw(big).polygon([tuple(p * 2) for p in (qa / np.array([W0, H0]) * np.array([w, h]))], outline=(255, 0, 0))
                big.save(samples / f"{code}-{number:02d}.png")
    for split, items in out.items():
        d = Path(a.out) / split
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "images.npy", np.stack([x[0] for x in items]))
        np.save(d / "corners.npy", np.stack([x[1] for x in items]))
        with open(d / "meta.jsonl", "w") as f:
            for x in items:
                f.write(json.dumps(x[2]) + "\n")
        (d / "manifest.json").write_text(json.dumps({"source": "midv-2020 photos (CC BY-SA 2.5)", "split": split, "n": len(items),
                                                      "dev_type": a.dev_type, "held_out_types": sorted(HELD_OUT_TYPES), "size": LONG}, indent=1))  # fmt: skip
        c.log(f"{split}: {len(items)} photos -> {d}")
    c.log(f"skipped {skipped}; frames annotated in the upright frame: {transposed}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--root")
    mk = sub.add_parser("make")
    mk.add_argument("--root")
    mk.add_argument("--out", required=True)
    mk.add_argument("--exclude-hashes")
    mk.add_argument("--dev-type", default="svk_id")
    mk.add_argument("--samples")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "make": cmd_make}[a.cmd](a)


if __name__ == "__main__":
    main()
