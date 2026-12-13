#!/usr/bin/env python3
"""Search and fetch openly licensed photos of cards and receipts lying on tables from Wikimedia Commons, with per-file licence records.

Evaluation data for the document outline finder: nothing fetched here is committed or used to train anything. Each file carries its own
licence on its Commons page; only CC0, public domain, CC BY and CC BY-SA files are kept. The record per file is the page URL, the
licence short name and URL, the author string and the credit line as Commons returns them, and the SHA-256 of the downloaded bytes.

    python3 rectify_commons.py search --out candidates.json
    python3 rectify_commons.py fetch --list picked.json --out DIR      # 1280 px wide JPEG thumbnails
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = "oneocr-eval-fetch/1.0 (OCR evaluation photos of cards and receipts; licence-checked per file)"

TERMS = [
    "identity card photograph table", "ID card on a table", "driving licence photograph", "driver's license card photo", "national identity card specimen",
    "receipt on a table", "paper receipt photograph", "till receipt", "shopping receipt photo", "credit card on a table", "bank card photograph",
    "business card on a desk", "student ID card", "health insurance card", "passport data page photograph", "library card", "boarding pass photograph",
    "ticket on a table photograph", "residence permit card", "membership card photograph",
]

ACCEPT = re.compile(r"^(cc0|public domain|pd\b|pd-|cc by(?!-n)|cc-by(?!-n)|cc by-sa|cc-by-sa|attribution)", re.I)
REJECT = re.compile(r"(-nc|-nd|\bnc\b|\bnd\b|gfdl|fair use|non-?commercial|no derivatives)", re.I)


def get(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    for k in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception:  # noqa: BLE001 - Commons answers 429 when asked too fast; retry any transient error
            time.sleep(10 * (k + 1))
    raise RuntimeError("API unreachable: " + url)


def clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()


def licence_ok(meta: dict) -> tuple[bool, str]:
    short = clean(meta.get("LicenseShortName", {}).get("value"))
    if not short or REJECT.search(short):
        return False, short
    return bool(ACCEPT.match(short)), short


def search(out: Path, per_term: int) -> None:
    found: dict[str, dict] = {}
    for term in TERMS:
        r = get({"action": "query", "format": "json", "generator": "search", "gsrsearch": term, "gsrnamespace": 6, "gsrlimit": per_term,
                 "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1280,
                 "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit|ImageDescription|Copyrighted|UsageTerms"})
        for p in r.get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [None])[0]
            if not ii or ii.get("mime") not in ("image/jpeg", "image/png") or p["title"] in found:
                continue
            meta = ii.get("extmetadata", {})
            ok, short = licence_ok(meta)
            if not ok:
                continue
            found[p["title"]] = {
                "title": p["title"], "page": ii.get("descriptionurl"), "thumb": ii.get("thumburl"), "width": ii.get("width"), "height": ii.get("height"),
                "licence": short, "licence_url": clean(meta.get("LicenseUrl", {}).get("value")), "author": clean(meta.get("Artist", {}).get("value")),
                "credit": clean(meta.get("Credit", {}).get("value")), "description": clean(meta.get("ImageDescription", {}).get("value"))[:200], "term": term,
            }
        time.sleep(1.0)
    out.write_text(json.dumps(sorted(found.values(), key=lambda d: d["title"]), indent=1))
    print(len(found), "candidates")


def fetch(list_path: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    picked = json.loads(list_path.read_text())
    records = []
    for i, d in enumerate(picked):
        name = f"c{i:03d}"
        dest = out / f"{name}.jpg"
        if not dest.exists():
            req = urllib.request.Request(d["thumb"], headers={"User-Agent": UA})
            for k in range(6):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        dest.write_bytes(r.read())
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(30 * (k + 1))
            time.sleep(8.0)
        if dest.exists():
            records.append({**d, "file": dest.name, "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()})
    (out / "licences.json").write_text(json.dumps(records, indent=1))
    print(len(records), "fetched")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--per-term", type=int, default=30)
    f = sub.add_parser("fetch")
    f.add_argument("--list", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    search(a.out, a.per_term) if a.cmd == "search" else fetch(a.list, a.out)
