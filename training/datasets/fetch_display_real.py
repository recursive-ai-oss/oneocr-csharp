#!/usr/bin/env python3
"""Fetch more real photo sets of meter and seven-segment displays (images and labels only).

    python3 fetch_display_real.py [--root DIR] [--only yandex_water_meters ssdi]

Data goes to <root>/real-display/<set>/ (default root: $ONEOCR_HOME/data). Standard library only, plus the `unrar` tool from
the unrar-free distribution for the one archive that needs it (path in $UNRAR, default `unrar`).

yandex_water_meters  1,244 photos of hot and cold water meters, with the reading and a polygon around the counter per photo.
                     Original: Yandex.Toloka crowd photos as published on Kaggle (CC BY-NC-ND 4.0, "Water Meters Dataset, 1244
                     Photos & Masks"). The Kaggle download needs an account, so the files come from a public Hugging Face
                     mirror pinned to one revision; the layout (images/, data.csv) is the original's. Licence and use as
                     allowed for display-reading data are in training/data/display_sources.yaml.
ssdi                 Seven Segment Display on Industry: 266 webcam frames of one fixed display, with a box and digit per
                     segment cell (label.pickle), plus digit crops. KMITL page: "free to use for academic researches";
                     the server needs legacy TLS renegotiation, which is switched on for this one download only.

SHA-256 of every file is written to <set>/SHA256SUMS so the set can be re-checked.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/datasets/rsnogueira/Watermeter/resolve/{rev}/{path}"
HF_REV = "46f350685bb03af3c1c3648a7e9495f77cab645e"
SSDI_URL = "http://prip.it.kmitl.ac.th/tmpUpload/d002.rar"
SSDI_SHA256 = "82e1054f15bde8d912f2acb19d8d39e43fe71f07ab78ff8b5da0c263fe6b5ec4"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def get(url: str, dest: Path, tries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            return
        except Exception as e:  # network hiccups and rate limits: back off and retry
            if i == tries - 1:
                raise
            log(f"retry {dest.name}: {e}")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def write_sums(root: Path) -> None:
    lines = [f"{sha256(p)}  {p.relative_to(root)}" for p in sorted(root.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def fetch_yandex(root: Path) -> None:
    d = root / "yandex_water_meters"
    if (d / "SHA256SUMS").exists():
        log("yandex_water_meters: done")
        return
    get(HF.format(rev=HF_REV, path="data.csv"), d / "data.csv")
    rows = list(csv.DictReader(open(d / "data.csv", encoding="utf-8")))
    log(f"yandex: {len(rows)} rows")

    def one(r: dict) -> None:
        dest = d / "images" / r["photo_name"]
        if not dest.exists():
            get(HF.format(rev=HF_REV, path="images/" + r["photo_name"]), dest)

    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(one, rows))
    write_sums(d)


def fetch_ssdi(root: Path) -> None:
    d = root / "ssdi"
    if (d / "SHA256SUMS").exists():
        log("ssdi: done")
        return
    d.mkdir(parents=True, exist_ok=True)
    arc = Path(tempfile.mkdtemp(dir=d)) / "d002.rar"
    cnf = arc.parent / "legacy.cnf"
    cnf.write_text("openssl_conf = o\n[o]\nssl_conf = s\n[s]\nsystem_default = d\n[d]\nOptions = UnsafeLegacyRenegotiation\n")
    subprocess.run(["curl", "-sSL", "-m", "300", "-o", str(arc), SSDI_URL], check=True, env={**os.environ, "OPENSSL_CONF": str(cnf)})
    if sha256(arc) != SSDI_SHA256:
        raise SystemExit("ssdi archive differs from the pinned SHA-256")
    subprocess.run([os.environ.get("UNRAR", "unrar"), "x", "-y", "-idq", str(arc), str(d) + "/"], check=True)
    shutil.rmtree(arc.parent)
    write_sums(d)


ROBOFLOW = {  # set name -> (workspace/project, version, licence as the project declares it)
    "rf_7seg_bhautik": ("bhautik-pithadiya/7-segment-display-gxhnj", 1, "Public Domain"),
    "rf_7seg_labmonitor": ("labmonitor/7-segment-digit-number-display", 1, "CC BY 4.0"),
    "rf_7seg_tmnsi": ("seven-segment-display/7-segment-tmnsi", 1, "CC BY 4.0"),
    "rf_7seg_pocorc": ("pocorc/seven-segment-digits-x5td4", 5, "CC BY 4.0"),
    "rf_meter_reader": ("workspace-6gwku/digital-meter-reader", 1, "CC BY 4.0"),
    "rf_digital_meter": ("piyush-kumar-uou3u/digital-meter-gzxcg", 1, "CC BY 4.0"),
    "rf_thermometer": ("datacluster-labs-agryi/digital-thermometer-reading", 1, "CC BY 4.0"),
}
KAGGLE = {  # set name -> (owner/dataset, licence as the dataset page declares it)
    "kg_7seg_loclaurote": ("loclaurote/seven-segment-display-dataset-yolov5", "CC0: Public Domain"),
    "kg_7seg_cramatsu": ("cramatsu/7-segment-display-yolov8", "MIT"),
}


def fetch_roboflow(root: Path, name: str) -> None:
    """COCO export of a Roboflow Universe project version; the key comes from $ROBOFLOW_API_KEY and is never written down."""
    d = root / name
    if (d / "SHA256SUMS").exists():
        log(f"{name}: done")
        return
    proj, ver, lic = ROBOFLOW[name]
    key = os.environ["ROBOFLOW_API_KEY"]
    with urllib.request.urlopen(f"https://api.roboflow.com/{proj}/{ver}/coco?api_key={key}", timeout=120) as r:
        body = json.load(r)
    if "export" not in body:
        raise SystemExit(f"{name}: no export link for version {ver} (keys: {sorted(body)})")
    link = body["export"]["link"]
    d.mkdir(parents=True, exist_ok=True)
    z = d / "export.zip"
    get(link, z)
    subprocess.run(["unzip", "-q", "-o", str(z), "-d", str(d)], check=True)
    z.unlink()
    (d / "SOURCE.json").write_text(json.dumps({"project": proj, "version": ver, "licence_as_declared": lic}))
    write_sums(d)


def fetch_kaggle(root: Path, name: str) -> None:
    """A Kaggle dataset through the kaggle command line; the token comes from $KAGGLE_API_TOKEN."""
    d = root / name
    if (d / "SHA256SUMS").exists():
        log(f"{name}: done")
        return
    ref, lic = KAGGLE[name]
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", ref, "-p", str(d), "--unzip", "-q"], check=True)
    (d / "SOURCE.json").write_text(json.dumps({"dataset": ref, "licence_as_declared": lic}))
    write_sums(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(os.environ.get("ONEOCR_HOME", "~/oneocr")).expanduser() / "data"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    root = Path(a.root) / "real-display"
    sets = {"yandex_water_meters": fetch_yandex, "ssdi": fetch_ssdi}
    sets.update({n: (lambda r, n=n: fetch_roboflow(r, n)) for n in ROBOFLOW})
    sets.update({n: (lambda r, n=n: fetch_kaggle(r, n)) for n in KAGGLE})
    for name, fn in sets.items():
        if not a.only or name in a.only:
            try:
                fn(root)
            except (SystemExit, Exception) as e:  # one unavailable set must not stop the others
                log(f"{name}: FAILED {e}")
    log(json.dumps({"root": str(root)}))


if __name__ == "__main__":
    main()
