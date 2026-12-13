#!/usr/bin/env python3
"""SmartDoc 2015 challenge 1 (CC BY 4.0): real phone-video frames of printed pages with the dataset's own corner quadrilaterals,
cut into the array format of `gen.outline_scene` for the document outline model.

Licence: CC BY 4.0 (https://github.com/jchazalon/smartdoc15-ch1-dataset README: "licensed under a Creative Commons Attribution 4.0
International License"; the original record https://zenodo.org/records/1230218 says the same). Attribution: Burie et al., "ICDAR2015
Competition on Smartphone Document Capture and OCR (SmartDoc)", ICDAR 2015. The labels are the dataset's own; nothing is labelled by us.

    python3 outline_smartdoc.py fetch   [--root DIR]               # frames.tar.gz, size and SHA-256 recorded
    uv run python datasets/outline_smartdoc.py make --root DIR --out OUT [--every 5] [--dev-background background03]

The dataset has 5 backgrounds x 30 pages. Consecutive frames are near-duplicates, so every `--every`-th frame is kept. Splitting is by
background: `dev` is one whole background (never trained on) and `train` the other four. The frames are 1920 x 1080 tablet previews;
they are scaled to a long side of 288, as the synthetic scenes are.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

LONG = 288


def cmd_fetch(a) -> None:
    m = c.load_manifest("smartdoc15")
    root = c.data_root(a.root) / "smartdoc15" / m["version"]
    arc = m["archives"]["frames"]
    sha = c.download(arc["url"], root / "frames.tar.gz", arc["size"], arc["sha256"] or None)
    (root / "SHA256.json").write_text(json.dumps({"frames.tar.gz": sha, "bytes": (root / "frames.tar.gz").stat().st_size}, indent=1))
    c.log(f"frames.tar.gz sha256 {sha}")


def cmd_make(a) -> None:
    import numpy as np
    from PIL import Image

    m = c.load_manifest("smartdoc15")
    arc = c.data_root(a.root) / "smartdoc15" / m["version"] / "frames.tar.gz"
    rows: dict[str, dict] = {}
    with tarfile.open(arc, "r:gz") as tf:
        meta_member = next(x for x in tf.getmembers() if x.name.endswith("metadata.csv.gz"))
        rd = csv.DictReader(io.TextIOWrapper(gzip.open(tf.extractfile(meta_member)), "utf-8"))
        for r in rd:
            rows[r["image_path"]] = r
    keep = {p for p, r in rows.items() if int(r["frame_index"]) % a.every == 0}
    out = {"train": [], "dev": []}
    with tarfile.open(arc, "r:gz") as tf:
        for member in tf:
            parts = member.name.split("/")
            first = next((i for i, x in enumerate(parts) if x.startswith("background")), None)
            rel = "/".join(parts[first:]) if first is not None else member.name
            if rel not in keep or not member.isfile():
                continue
            r = rows[rel]
            im = Image.open(io.BytesIO(tf.extractfile(member).read())).convert("RGB")
            W0, H0 = im.size
            s = LONG / max(W0, H0)
            w, h = max(1, round(W0 * s)), max(1, round(H0 * s))
            im = im.resize((w, h), Image.LANCZOS)
            arr = np.full((LONG, LONG, 3), 128, dtype=np.uint8)
            arr[:h, :w] = np.asarray(im)
            q = np.array([[r["tl_x"], r["tl_y"]], [r["tr_x"], r["tr_y"]], [r["br_x"], r["br_y"]], [r["bl_x"], r["bl_y"]]], dtype=np.float64)
            area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))) / (W0 * H0)
            split = "dev" if r["bg_name"] == a.dev_background else "train"
            pres = 1.0 if 0.02 <= area < 0.9 else 0.0
            out[split].append((arr, (q / np.array([W0, H0])).astype(np.float32), {
                "scene": "real", "source": "smartdoc15-ch1", "doc_kind": r["modeltype_name"], "model": r["model_name"], "bg": r["bg_name"], "frame": int(r["frame_index"]),
                "size": [w, h], "presence": pres, "area": round(float(area), 4), "visible": round(float(area), 4)}))  # fmt: skip
    for split, items in out.items():
        d = Path(a.out) / split
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "images.npy", np.stack([x[0] for x in items]))
        np.save(d / "corners.npy", np.stack([x[1] for x in items]))
        with open(d / "meta.jsonl", "w") as f:
            for x in items:
                f.write(json.dumps(x[2]) + "\n")
        (d / "manifest.json").write_text(json.dumps({"source": "smartdoc15-ch1 v2.0.0 (CC BY 4.0)", "split": split, "n": len(items), "every": a.every,
                                                      "dev_background": a.dev_background, "size": LONG}, indent=1))  # fmt: skip
        c.log(f"{split}: {len(items)} frames -> {d}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--root")
    mk = sub.add_parser("make")
    mk.add_argument("--root")
    mk.add_argument("--out", required=True)
    mk.add_argument("--every", type=int, default=5)
    mk.add_argument("--dev-background", default="background03")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "make": cmd_make}[a.cmd](a)


if __name__ == "__main__":
    main()
