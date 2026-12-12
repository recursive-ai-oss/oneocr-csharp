#!/usr/bin/env python3
"""List and fetch openly licensed photos of device displays from Wikimedia Commons, with per-file licence records.

Licence: every file carries its own licence on its Commons page; only CC0, public domain, CC BY and CC BY-SA files are kept
(`ACCEPT` below). Anything else, and anything whose licence the API does not state, is dropped. The record kept per file is the page URL,
the licence short name and URL, the author string and the credit line exactly as Commons returns them, plus the SHA-256 of the
downloaded bytes, so the attribution can be reproduced.

    python3 display_commons.py search --out candidates.json          # query the API with the search terms below
    python3 display_commons.py fetch --list picked.json --out DIR    # download the picked titles (1600 px wide thumbnails)

Commons asks API clients to send a descriptive User-Agent; this one names the purpose.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = "oneocr-eval-fetch/1.0 (OCR evaluation set of display photos; licence-checked per file)"

TERMS = [
    "digital thermometer display", "clinical thermometer digital", "blood glucose meter", "glucometer", "blood pressure monitor display",
    "sphygmomanometer digital", "digital kitchen scale", "bathroom scale digital display", "digital clock LED", "alarm clock LCD",
    "digital multimeter", "seven-segment display", "7-segment display", "LCD display digits", "LED display digits", "electricity meter display",
    "gas meter digital", "thermostat display", "pulse oximeter", "weather station display", "digital caliper", "stopwatch digital",
    "pocket calculator display", "digital scale readout", "tachometer digital", "fuel pump display price", "electronic scoreboard", "radio clock display",
    "microwave oven display", "digital voltmeter", "power supply display", "temperature display digital", "VFD display", "nixie", "digital watch",
    "oven timer display", "thermometer hygrometer digital", "pedometer", "water meter digital", "heart rate monitor display",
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
        except Exception:  # noqa: BLE001 - retry any transient network error; Commons answers 429 when asked too fast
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
                 "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1600, "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit|ImageDescription|Copyrighted|UsageTerms|DateTimeOriginal|Categories"})  # fmt: skip
        for p in r.get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [None])[0]
            if not ii or ii.get("mime") not in ("image/jpeg", "image/png") or p["title"] in found:
                continue
            meta = ii.get("extmetadata", {})
            ok, short = licence_ok(meta)
            if not ok:
                continue
            found[p["title"]] = {
                "title": p["title"], "page": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(p["title"].replace(" ", "_")),
                "licence": short, "licence_url": clean(meta.get("LicenseUrl", {}).get("value")), "author": clean(meta.get("Artist", {}).get("value")),
                "credit": clean(meta.get("Credit", {}).get("value")), "description": clean(meta.get("ImageDescription", {}).get("value"))[:300],
                "categories": clean(meta.get("Categories", {}).get("value"))[:300], "size": [ii["width"], ii["height"]], "thumb": ii.get("thumburl"),
                "url": ii["url"], "term": term,
            }  # fmt: skip
        time.sleep(2.0)
    out.write_text(json.dumps(sorted(found.values(), key=lambda x: x["title"]), indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(found), "licence-accepted candidates")


def fetch(lst: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(lst.read_text())
    for row in rows:
        name = f"{row['id']}.jpg"
        dest = out / name
        if not dest.exists():
            req = urllib.request.Request(row["thumb"] or row["url"], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                dest.write_bytes(r.read())
            time.sleep(1.0)
        row["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    lst.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


def thumbs(cand: Path, out: Path, width: int, ids: list[str], pause: float) -> None:
    """Download `width`-pixel renditions of the candidates `ids` (all when empty). Commons answers 429 to fast clients: wait and retry."""
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in json.loads(cand.read_text()) if not ids or r["id"] in ids]
    for r in rows:
        dest = out / f"{r['id']}.jpg"
        if dest.exists():
            continue
        # the standard thumbnail path is built from the original's path, so small originals get a thumbnail too instead of a full download
        m = re.match(r"(https://upload.wikimedia.org/wikipedia/commons)/(\w/\w\w/)([^/]+)$", r["url"].split("?")[0])
        url = f"{m[1]}/thumb/{m[2]}{m[3]}/{width}px-{m[3]}" if m else r["url"]
        for k in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=90) as resp:
                    dest.write_bytes(resp.read())
                break
            except urllib.error.HTTPError as e:
                if e.code != 429:  # a missing rendition is skipped, only rate limits are worth waiting for
                    break
                time.sleep(min(900, int(e.headers.get("Retry-After", "60")) + 5))  # Commons names the wait it wants; honour it
            except Exception:  # noqa: BLE001
                time.sleep(10)
        time.sleep(pause)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--per-term", type=int, default=50)
    f = sub.add_parser("fetch")
    f.add_argument("--list", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("thumbs")
    t.add_argument("--candidates", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--width", type=int, default=500)
    t.add_argument("--ids", nargs="*", default=[])
    t.add_argument("--pause", type=float, default=3.0)
    a = ap.parse_args()
    if a.cmd == "search":
        search(a.out, a.per_term)
    elif a.cmd == "fetch":
        fetch(a.list, a.out)
    else:
        thumbs(a.candidates, a.out, a.width, a.ids, a.pause)
