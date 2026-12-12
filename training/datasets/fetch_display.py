#!/usr/bin/env python3
"""Fetch the real photo sets used for seven-segment and meter display reading.

Sources and licences as found are in manifests/display.json and
training/data/display_sources.yaml. Standard library only; run from this directory:

    python3 fetch_display.py [--root DIR] [--only NAME ...] [--keep-raw]

Data goes to <root>/display/v1/<source>/ (`raw/` archives are deleted after
extraction unless --keep-raw). Pins: a file with an empty sha256 is fetched,
and the observed SHA-256 is written to the source's DONE.json and printed, so
it can be pinned in the manifest; a pinned file that differs is an error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def fetch_source(name: str, src: dict, ds: Path, keep_raw: bool) -> None:
    done = ds / "DONE.json"
    if done.exists():
        c.log(f"{name}: already complete")
        return
    ds.mkdir(parents=True, exist_ok=True)
    raw = ds / "raw"
    seen = {}
    for f in src["files"]:
        dest = raw / f["save_as"]
        digest = c.download(f["url"], dest, f.get("size"), f.get("sha256") or None)
        if f.get("md5") and md5_file(dest) != f["md5"]:
            raise SystemExit(f"{dest.name}: md5 differs from the pinned one")
        seen[f["id"]] = {"sha256": digest, "bytes": dest.stat().st_size}
        c.log(f"{name}/{f['id']}: {digest} {dest.stat().st_size} bytes")
        if f.get("extract"):
            with zipfile.ZipFile(dest) as z:
                z.extractall(ds / "files")
        else:
            (ds / "files").mkdir(exist_ok=True)
            shutil.copy2(dest, ds / "files" / f["save_as"])
    done.write_text(json.dumps({"source": name, "licence": src["licence"], "files": seen}, indent=1))
    if not keep_raw:
        shutil.rmtree(raw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--keep-raw", action="store_true")
    a = ap.parse_args()
    m = c.load_manifest("display")
    base = c.data_root(a.root) / m["name"] / m["version"]
    for name, src in m["sources"].items():
        if a.only and name not in a.only:
            continue
        fetch_source(name, src, base / name, a.keep_raw)


if __name__ == "__main__":
    main()
