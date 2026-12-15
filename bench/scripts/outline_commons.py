#!/usr/bin/env python3
"""Find and fetch openly licensed photos for the document-outline evaluation set from Wikimedia Commons.

Builds on rectify_commons.py (same licence filter: CC0, public domain, CC BY, CC BY-SA only; every file keeps its own licence
record). Adds search terms for the hard classes (receipts and letters on tables, cards in plastic sleeves, hands holding or
covering a document, strong tilt, pale paper on pale surfaces) and for pictures with no document at all.

    python3 outline_commons.py search --out cands.json [--skip known.json]
    python3 outline_commons.py fetch --list picked.json --out DIR --prefix k
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rectify_commons as rc  # noqa: E402

TERMS = [
    "receipt on a table", "shopping receipt photograph", "cash register receipt", "restaurant bill receipt", "thermal paper receipt",
    "letter on a desk photograph", "paper letter on table", "document lying on a table", "invoice on a desk", "sheet of paper on a table photo",
    "printed page on a desk", "form on a clipboard", "handwritten letter photograph", "official letter envelope", "bank statement paper",
    "identity card in plastic sleeve", "card holder id card", "ID card lanyard badge", "identity card held in hand", "hand holding a card",
    "hand holding a receipt", "hand holding a document", "person holding paper", "passport in hand", "driving licence in hand",
    "credit card in hand", "business card in hand", "ticket in hand", "paper held at an angle", "document photographed at an angle",
    "white paper on white table", "white card on white background", "pale card on light surface", "id card on white desk",
    "specimen identity card", "sample driving licence", "specimen passport", "national identity card sample", "residence permit sample card",
    "health insurance card sample", "ration card photograph", "voter id card sample", "student card sample", "membership card on table",
    "gift card photograph", "loyalty card photograph", "library card on table", "transit card on table", "badge on desk",
    "certificate on a table photograph", "diploma on a desk", "menu on a table photograph", "flyer on a table photograph", "map sheet on a table",
]

NODOC_TERMS = [
    "wooden desk photograph", "empty table top view", "keyboard and mouse on desk", "cloth texture table", "tabletop with coins",
    "desk with pens and notebook closed", "table with cups", "smartphone on a table", "wallet on a table", "book cover on a table",
    "tablecloth top view", "desk surface top view", "coffee cup on a wooden table", "bag on a table", "remote control on table",
]


def search(out: Path, terms: list[str], per_term: int, skip: set[str]) -> None:
    found: dict[str, dict] = {}
    for term in terms:
        r = rc.get({"action": "query", "format": "json", "generator": "search", "gsrsearch": term, "gsrnamespace": 6, "gsrlimit": per_term,
                    "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1280,
                    "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit|ImageDescription|Copyrighted|UsageTerms"})
        for p in r.get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [None])[0]
            if not ii or ii.get("mime") not in ("image/jpeg", "image/png") or p["title"] in found or p["title"] in skip:
                continue
            if (ii.get("width") or 0) < 1000 or (ii.get("height") or 0) < 700:
                continue
            meta = ii.get("extmetadata", {})
            ok, short = rc.licence_ok(meta)
            if not ok:
                continue
            found[p["title"]] = {
                "title": p["title"], "page": ii.get("descriptionurl"), "thumb": ii.get("thumburl"), "width": ii.get("width"), "height": ii.get("height"),
                "licence": short, "licence_url": rc.clean(meta.get("LicenseUrl", {}).get("value")), "author": rc.clean(meta.get("Artist", {}).get("value")),
                "credit": rc.clean(meta.get("Credit", {}).get("value")), "description": rc.clean(meta.get("ImageDescription", {}).get("value"))[:200], "term": term,
            }
        time.sleep(1.0)
    out.write_text(json.dumps(sorted(found.values(), key=lambda d: d["title"]), indent=1))
    print(len(found), "candidates")


def fetch(list_path: Path, out: Path, prefix: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    picked = json.loads(list_path.read_text())
    records = []
    for i, d in enumerate(picked):
        name = f"{prefix}{i:03d}"
        dest = out / f"{name}.jpg"
        if not dest.exists():
            req = urllib.request.Request(d["thumb"], headers={"User-Agent": rc.UA})
            for k in range(6):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        dest.write_bytes(r.read())
                    break
                except Exception:  # noqa: BLE001 - Commons throttles; retry any transient error
                    time.sleep(30 * (k + 1))
            time.sleep(5.0)
        if dest.exists():
            records.append({**d, "file": dest.name, "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()})
    (out / "licences.json").write_text(json.dumps(records, indent=1))
    print(len(records), "fetched")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--per-term", type=int, default=25)
    s.add_argument("--nodoc", action="store_true")
    s.add_argument("--skip", type=Path)
    f = sub.add_parser("fetch")
    f.add_argument("--list", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--prefix", default="k")
    a = ap.parse_args()
    if a.cmd == "search":
        skip = {d["title"] for d in json.loads(a.skip.read_text())} if a.skip else set()
        search(a.out, NODOC_TERMS if a.nodoc else TERMS, a.per_term, skip)
    else:
        fetch(a.list, a.out, a.prefix)
