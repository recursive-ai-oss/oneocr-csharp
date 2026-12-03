"""Wikipedia text for the multi-script generators: pinned dump, byte-range samples, cleaned paragraphs.

  uv run python -m data.wiki fetch   [--langs zh,ja,...]   # download the pinned byte ranges, verify/record SHA-256 (texts_ms.yaml)
  uv run python -m data.wiki extract [--langs ...]         # clean them into $ONEOCR_TEXT_ROOT/ms/<lang>.jsonl

Source: the Wikimedia dumps of `<lang>wiki` at the dump date below (https://dumps.wikimedia.org/<lang>wiki/<date>/), file
`<lang>wiki-<date>-pages-articles-multistream.xml.bz2`. A multistream dump is many independent bzip2 streams, so any byte range can be
read from the first stream header inside it: for each language a few ranges spread evenly across the file are downloaded (HTTP Range), each
range is cut at its first and last complete stream, and every range's SHA-256 is recorded. The dump of that date is immutable; if the
Wikimedia servers have rotated it away, move the date and regenerate the manifest.

Licence: article text is CC BY-SA 4.0 and GFDL (https://dumps.wikimedia.org/legal.html); the attribution is in `data/LICENCES-ms.md`.

Articles are split by a hash of language and page id: 80% train, 10% dev, 10% sealed. The generators of a split read only its articles, so a
text never appears in two splits. Redirects, non-article namespaces and lines that still hold wiki markup are dropped. Chinese is converted to
pure simplified (`zh-Hans`) and pure traditional (`zh-Hant`) text with OpenCC's own tables (t2s, then s2twp), because the Chinese
Wikipedia mixes the two.
"""

from __future__ import annotations

import bz2
import hashlib
import html
import json
import os
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).parent
MANIFEST = HERE / "texts_ms.yaml"
DUMP_DATE = "20261101"
CHUNK = 3 * 1024 * 1024
# language -> number of byte ranges sampled across the dump
LANGS = {"zh": 8, "ja": 8, "ko": 8, "ar": 8, "fa": 6, "ur": 6, "he": 6, "hi": 4, "bn": 4, "ta": 4, "te": 4, "gu": 3, "pa": 3, "kn": 3, "ml": 4, "or": 3}
MEDIA = (".jpg", ".jpeg", ".png", ".svg", ".gif", ".webp", ".ogg", ".pdf", ".tif", ".tiff", ".webm", ".mp3", ".ogv", ".oga")
# Unicode blocks a language's paragraphs must mostly consist of (plus digits, spaces, ASCII punctuation, Latin words).
BLOCKS = {
    "zh": [(0x3400, 0x9FFF)], "ja": [(0x3040, 0x30FF), (0x3400, 0x9FFF)], "ko": [(0xAC00, 0xD7A3), (0x3131, 0x3163)],
    "ar": [(0x0600, 0x06FF)], "fa": [(0x0600, 0x06FF)], "ur": [(0x0600, 0x06FF)], "he": [(0x0590, 0x05FF)],
    "hi": [(0x0900, 0x097F)], "bn": [(0x0980, 0x09FF)], "ta": [(0x0B80, 0x0BFF)], "te": [(0x0C00, 0x0C7F)], "gu": [(0x0A80, 0x0AFF)],
    "pa": [(0x0A00, 0x0A7F)], "kn": [(0x0C80, 0x0CFF)], "ml": [(0x0D00, 0x0D7F)], "or": [(0x0B00, 0x0B7F)],
}


def text_root() -> Path:
    return Path(os.environ.get("ONEOCR_TEXT_ROOT", "texts-cache")) / "ms"


def url(lang: str) -> str:
    return f"https://dumps.wikimedia.org/{lang}wiki/{DUMP_DATE}/{lang}wiki-{DUMP_DATE}-pages-articles-multistream.xml.bz2"


def http_range(u: str, start: int, length: int) -> bytes:
    req = urllib.request.Request(u, headers={"Range": f"bytes={start}-{start + length - 1}", "User-Agent": "oneocr-texts"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def total_size(u: str) -> int:
    req = urllib.request.Request(u, method="HEAD", headers={"User-Agent": "oneocr-texts"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def streams(data: bytes) -> list[bytes]:
    """Decompressed contents of every complete bzip2 stream inside `data`, starting at the first stream header."""
    m = re.search(rb"BZh[1-9]\x31\x41\x59\x26\x53\x59", data)
    out = []
    pos = m.start() if m else len(data)
    while pos < len(data):
        d = bz2.BZ2Decompressor()
        try:
            out.append(d.decompress(data[pos:]))
        except (OSError, EOFError):
            break
        if not d.eof:  # the range ends inside this stream: drop it
            out.pop()
            break
        pos = len(data) - len(d.unused_data)
    return out


def fetch(langs: list[str]) -> None:
    root = text_root()
    root.mkdir(parents=True, exist_ok=True)
    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {"dump_date": DUMP_DATE, "languages": {}}
    for lang in langs:
        u = url(lang)
        size = total_size(u)
        entries = []
        for i in range(LANGS[lang]):
            start = int(size * (i + 0.5) / LANGS[lang]) - CHUNK // 2
            cache = root / "raw" / f"{lang}-{i}.bz2"
            cache.parent.mkdir(parents=True, exist_ok=True)
            prev = next((e for e in manifest["languages"].get(lang, {}).get("ranges", []) if e["start"] == start), None)
            if cache.exists():
                data = cache.read_bytes()
            else:
                data = http_range(u, start, CHUNK)
                cache.write_bytes(data)
            sha = hashlib.sha256(data).hexdigest()
            if prev and prev["sha256"] != sha:
                sys.exit(f"{lang} range {i}: SHA-256 differs from the manifest")
            entries.append({"start": start, "length": len(data), "sha256": sha})
        manifest["languages"][lang] = {"url": u, "size": size, "ranges": entries}
        print(lang, size, len(entries), flush=True)
    MANIFEST.write_text("# Generated by `python -m data.wiki fetch`: Wikipedia dump byte ranges, CC BY-SA 4.0 / GFDL (see LICENCES-ms.md).\n"
                        + yaml.safe_dump(manifest, sort_keys=True), encoding="utf-8")


# ---------------------------------------------------------------- wikitext cleaning

_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_TABLE = re.compile(r"\{\|[^{}]*?\|\}", re.S)
_REF = re.compile(r"<ref\b[^>]*?/>|<ref\b[^>]*>.*?</ref>", re.S | re.I)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_TAGS = re.compile(r"</?[A-Za-z][^>]*>")
_EXT = re.compile(r"\[(?:https?:)?//[^\s\]]+\s*([^\]]*)\]")
_BARE = re.compile(r"https?://\S+")
_VARIANT = re.compile(r"-\{(?:[^{}]*?;)?\s*(?:zh-hans|zh-cn|zh)\s*:([^;{}]*?)(?:;[^{}]*)?\}-", re.I)
_VARIANT_PLAIN = re.compile(r"-\{([^{}:]*)\}-")


def _links(text: str) -> str:
    """Replace [[target|label]] by label and drop file, category and interlanguage links (balanced scan for nested links)."""
    out, i, n = [], 0, len(text)
    while i < n:
        j = text.find("[[", i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        depth, k = 1, j + 2
        while k < n and depth:
            if text.startswith("[[", k):
                depth += 1
                k += 2
            elif text.startswith("]]", k):
                depth -= 1
                k += 2
            else:
                k += 1
        if depth:  # unbalanced: drop the rest of the line
            out.append(text[j + 2:].split("\n", 1)[0])
            i = n
            break
        inner = text[j + 2:k - 2]
        i = k
        head = inner.split("|", 1)[0]
        prefix = head.split(":", 1)[0] if ":" in head else ""
        if prefix and len(prefix) <= 3 and prefix.isascii() and prefix.islower():
            continue  # interlanguage link
        if prefix and head.lower().endswith(MEDIA):
            continue
        line_start = j == 0 or text[j - 1] == "\n"
        line_end = i >= n or text[i] == "\n"
        if prefix and line_start and line_end:
            continue  # category (localised name) alone on its line
        if prefix and prefix.isascii() and prefix.lower() in ("file", "image", "category", "media", "special"):
            continue
        out.append(_links(inner.split("|")[-1]) if "|" in inner else _links(inner))
    return "".join(out)


def clean(wikitext: str, lang: str) -> list[str]:
    t = html.unescape(wikitext)
    t = _COMMENT.sub("", t)
    t = _REF.sub("", t)
    t = re.sub(r"<(math|gallery|source|syntaxhighlight|code|pre|nowiki|timeline|score|imagemap|poem)\b.*?</\1>", "", t, flags=re.S | re.I)
    for _ in range(8):
        t2 = _TEMPLATE.sub("", t)
        if t2 == t:
            break
        t = t2
    for _ in range(3):
        t = _TABLE.sub("", t)
    if lang == "zh":
        t = _VARIANT.sub(r"\1", t)
        t = _VARIANT_PLAIN.sub(r"\1", t)
    t = _links(t)
    t = _EXT.sub(r"\1", t)
    t = _BARE.sub("", t)
    t = _TAGS.sub("", t)
    t = t.replace("'''", "").replace("''", "")
    paras = []
    for line in t.split("\n"):
        line = line.strip()
        line = re.sub(r"^[*#:;]+\s*", "", line)
        line = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", line)
        if any(c in line for c in "{}|<>[]") or line.startswith(("!", "__")):
            continue
        line = re.sub(r"\s+", " ", unicodedata.normalize("NFC", line)).strip()
        if len(line) >= 6 and _script_share(line, lang) >= 0.5:
            paras.append(line)
    return paras


def _script_share(line: str, lang: str) -> float:
    blocks = BLOCKS[lang]
    letters = [c for c in line if c.isalpha()]
    if not letters:
        return 0.0
    return sum(any(lo <= ord(c) <= hi for lo, hi in blocks) for c in letters) / len(letters)


def split_of(lang: str, page_id: str) -> str:
    h = int(hashlib.sha256(f"{lang}:{page_id}".encode()).hexdigest()[:8], 16) % 10
    return "dev" if h == 8 else "sealed" if h == 9 else "train"


_PAGE = re.compile(r"<page>\s*<title>(.*?)</title>\s*<ns>(\d+)</ns>\s*<id>(\d+)</id>(.*?)</page>", re.S)
_TEXT = re.compile(r"<text\b[^>]*>(.*?)</text>", re.S)


def extract(langs: list[str]) -> None:
    from opencc import OpenCC

    root = text_root()
    t2s, s2t = OpenCC("t2s"), OpenCC("s2twp")
    for lang in langs:
        outs = {"zh": ["zh-Hans", "zh-Hant"]}.get(lang, [lang])
        files = {o: open(root / f"{o}.jsonl", "w", encoding="utf-8") for o in outs}
        counts = {o: {"train": 0, "dev": 0, "sealed": 0} for o in outs}
        for raw in sorted((root / "raw").glob(f"{lang}-*.bz2"), key=lambda p: int(p.stem.rsplit("-", 1)[1])):
            for s in streams(raw.read_bytes()):
                for m in _PAGE.finditer(s.decode("utf-8", "replace")):
                    _title, ns, pid, body = m.groups()
                    if ns != "0" or "<redirect" in body[:400]:
                        continue
                    tm = _TEXT.search(body)
                    if not tm:
                        continue
                    sp = split_of(lang, pid)
                    for k, para in enumerate(clean(tm.group(1), lang)):
                        for o in outs:
                            p = para
                            if o == "zh-Hans":
                                p = t2s.convert(para)
                            elif o == "zh-Hant":
                                p = s2t.convert(t2s.convert(para))
                            files[o].write(json.dumps({"lang": o, "page": int(pid), "para": k, "split": sp, "text": p}, ensure_ascii=False) + "\n")
                            counts[o][sp] += 1
        for o, f in files.items():
            f.close()
            print(o, counts[o], flush=True)


def main() -> None:
    args = sys.argv[1:]
    cmd = args[0] if args else "fetch"
    langs = list(LANGS)
    if "--langs" in args:
        langs = args[args.index("--langs") + 1].split(",")
    {"fetch": fetch, "extract": extract}[cmd](langs)


if __name__ == "__main__":
    main()
