"""Real-sourced rows for the multi-script sets: translated public PDFs and language-edition Wikipedia pages.

    python -m oneocr_bench.ms_real pdf-fetch --list PDFS.json --out DIR
    python -m oneocr_bench.ms_real pdf-cut   --pdfs DIR --list PDFS.json --split dev|sealed --seeds FILE|env:NAME --pdftruth PdfTruth.dll --out ROOT
    python -m oneocr_bench.ms_real web-cut   --split dev|sealed --seeds FILE|env:NAME --out ROOT [--langs ar ja ...] [--articles 40]
    python -m oneocr_bench.ms_real finish    ROOT --name NAME --split dev|sealed       # writes ROOT/manifest.json (the sets the scorer reads)

Rows are `ms-<lang>-pdf` and `ms-<lang>-web`, in the layout of the generated sets (pages/, truth/<id>.txt|json, manifest.json), so the
Tesseract runner and the scorer take them unchanged.

PDF rows. PDFS.json is a private list [{"url", "lang", "agency"}]. A page is kept only when poppler and OnePdf agree on it under the strict rules
of `realpdf.judge` (same characters, word boxes within 3 pt, same order, no invisible text, no image, ink under every word); the thresholds on the
number of words are lowered because unspaced scripts have few whitespace-separated words. Truth is the poppler word sequence in content-stream
order. Text layers of right-to-left and Indic scripts are often stored in visual order or with broken maps; those pages fail the order and
character agreement and are dropped, which is why the cut reports how many pages survive per language.

Web rows. Articles come from the Wikipedia articles that the training texts do not use: `data/wiki.py` splits articles by a hash of language and
page id, and a dev cut draws from the dev articles, a sealed cut from the sealed ones (disjoint by construction; the cut records the page ids and
revision ids). Each article is loaded at its pinned revision in headless Chromium, made text-exact as in `realweb` (every glyph a DOM text node;
words a hit test cannot confirm are dropped), reduced to the article's own text (headings, paragraphs, lists: infoboxes, tables, navigation and
figures are hidden, so DOM order is reading order), and drawn in a held-out open font of the cut's split where the script has one. The text is
CC BY-SA 4.0 and credited in THIRD-PARTY-NOTICES; pages are not redistributed.
"""

from __future__ import annotations

import io
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from itertools import zip_longest
from pathlib import Path

import PIL

from . import realpdf, realweb
from .ms_sets import key
from .render import text_of, write_page

TRAINING = Path(os.environ.get("ONEOCR_TRAINING", Path(__file__).resolve().parents[2] / "training"))
sys.path.insert(0, str(TRAINING))

UNSPACED = {"zh-Hans", "zh-Hant", "ja"}
WIKI_HOST = {"zh-Hans": "zh", "zh-Hant": "zh", "ja": "ja", "ko": "ko", "ar": "ar", "fa": "fa", "ur": "ur", "he": "he", "hi": "hi", "bn": "bn", "ta": "ta",
             "te": "te", "gu": "gu", "pa": "pa", "kn": "kn", "ml": "ml", "or": "or"}
VARIANT = {"zh-Hans": "zh-hans", "zh-Hant": "zh-hant"}
CHROME_CSS = """
.vector-header-container,.vector-column-start,.vector-column-end,#mw-page-base,#mw-head-base,#mw-head,#mw-panel,.vector-sticky-header,.infobox,
.infobox_v2,table,.navbox,.thumb,figure,.mw-references-wrap,ol.references,.reflist,#toc,.vector-toc,footer,.mw-footer,#footer,#catlinks,.hatnote,.sidebar,
.ambox,.mbox-small,.noprint,.mw-editsection,.vector-page-toolbar,.vector-page-titlebar,#siteSub,#contentSub,.mw-indicators,.printfooter,
.mw-authority-control,.navigation-not-searchable,.mw-empty-elt,.metadata{display:none !important}
body{background:#fff !important} .mw-page-container,.mw-body,#content{margin:0 !important;border:0 !important;max-width:none !important;padding:0 24px !important}
.mw-page-container-inner,.vector-main-menu-container{display:block !important}
"""


def _seed(spec: str) -> int:
    return int(os.environ[spec[4:]]) if spec.startswith("env:") else int(json.loads(Path(spec).read_text())["seed"])


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": realweb.UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


# ------------------------------------------------------------------------------------------------------------------------ PDF rows

def pdf_fetch(a) -> None:
    entries = json.loads(Path(a.list).expanduser().read_text())
    ns = type("A", (), {"list": a.list, "out": a.out, "max_bytes": realpdf.MAX_FETCH_BYTES})
    realpdf.fetch(ns)
    fetched = json.loads((Path(a.out).expanduser() / "FETCHED.json").read_text())
    for row, e in zip(fetched, entries, strict=True):
        row["lang"] = e["lang"]
        row["agency"] = e.get("agency", row.get("source", ""))
    (Path(a.out).expanduser() / "FETCHED.json").write_text(json.dumps(fetched, indent=1) + "\n")


def pdf_cut(a) -> None:
    base = _seed(a.seeds)
    pdf_dir, out = Path(a.pdfs).expanduser(), Path(a.out).expanduser()
    fetched = [r for r in json.loads((pdf_dir / "FETCHED.json").read_text()) if r.get("ok")]
    cands: dict[str, list[dict]] = {}
    log: list[dict] = []
    for r in fetched:
        path, lang = pdf_dir / r["file"], r["lang"]
        n = r["pages"]
        rng = random.Random(f"{base}:{r['file']}")
        pages = sorted(rng.sample(range(1, n + 1), min(n, a.scan_per_doc)))
        tp = realpdf.dotnet_run(a.pdftruth, path, pages)
        ok = 0
        for p in pages:
            if p not in tp:
                log.append({"file": r["file"], "lang": lang, "page": p, "result": "PdfTruth returned no page"})
                continue
            try:
                cand, why, info = realpdf.judge(path, p, tp[p], min_words=a.min_words, clean_words=(a.min_words, 10_000))
            except Exception as exc:  # noqa: BLE001 - one bad page must not stop the cut
                cand, why, info = None, f"{type(exc).__name__}: {str(exc)[:80]}", {}
            log.append({"file": r["file"], "lang": lang, "page": p, "result": why, **info})
            if cand:
                ok += 1
                cand.update(file=r["file"], page=p, info=info, url=r["url"], sha=r["sha256"], agency=r["agency"], lang=lang)
                cands.setdefault(lang, []).append(cand)
        print(r["file"], lang, f"{ok}/{len(pages)} pages accepted", flush=True)
    sets = {}
    for lang, pool in sorted(cands.items()):
        rng = random.Random(f"{base}:{lang}")
        rng.shuffle(pool)
        by_doc: dict[str, list[dict]] = {}
        for c in pool:
            by_doc.setdefault(c["file"], []).append(c)
        order = [c for row in zip_longest(*by_doc.values()) for c in row if c]  # one page per document in turn, so no document fills the row
        per: dict[str, int] = {}
        picks = []
        for c in order:
            if len(picks) >= a.target:
                break
            if per.get(c["file"], 0) >= a.per_doc:
                continue
            per[c["file"]] = per.get(c["file"], 0) + 1
            picks.append(c)
        name = f"ms-{key(lang)}-pdf"
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        entries = []
        for i, c in enumerate(picks):
            pid = f"{name.split('-', 1)[1]}-{i:03d}"
            words = c["words"]
            for t in words:
                t.pop("_i", None)
            buf = io.BytesIO()
            c["img"].save(buf, "PNG", compress_level=6)
            truth = {"id": pid, "set": name, "category": "pdf", "lang": lang, "source": "born-digital PDF text layer", "pdf_page": c["page"],
                     "image": {"width": c["img"].size[0], "height": c["img"].size[1], "dpi": realpdf.DPI}, "words": words, "text": text_of(words),
                     "order": "content-stream order of the text layer, checked against two readers", "checks": c["info"]}
            e = write_page(d, pid, buf.getvalue(), "png", truth)
            e.update(agency=c["agency"], url=c["url"], pdf_sha256=c["sha"], pdf_page=c["page"], checks=c["info"])
            entries.append(e)
        m = {"set": name, "lang": lang, "category": "pdf", "count": len(entries), "target": a.target, "pillow": PIL.__version__, "pages": entries}
        (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n")
        sets[name] = len(entries)
    (out / "PDF-CUT-LOG.json").write_text(json.dumps(log, ensure_ascii=False, indent=1) + "\n")
    survive: dict[str, list[int]] = {}
    for x in log:
        s = survive.setdefault(x["lang"], [0, 0])
        s[1] += 1
        s[0] += x["result"] == "ok"
    print("pages accepted / examined per language:", json.dumps(survive))
    print("rows:", json.dumps(sets))
    reasons: dict[str, int] = {}
    for x in log:
        k = re.sub(r"\(.*?\)", "", x["result"]).strip()
        reasons[k] = reasons.get(k, 0) + 1
    print(json.dumps(dict(sorted(reasons.items(), key=lambda kv: -kv[1])), indent=1))


# ------------------------------------------------------------------------------------------------------------------------ web rows

def split_articles(lang: str, split: str) -> list[int]:
    from gen.ms_text import LANGS, corpus_dir

    ids: dict[int, int] = {}
    with open(corpus_dir() / f"{LANGS[lang].corpus}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == split:
                ids[r["page"]] = ids.get(r["page"], 0) + 1
    return [p for p, n in sorted(ids.items()) if n >= 6]  # articles with enough running text


def revisions(host: str, ids: list[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        q = urllib.parse.urlencode({"action": "query", "pageids": "|".join(map(str, chunk)), "prop": "revisions", "rvprop": "ids", "format": "json"})
        data = json.loads(_get(f"https://{host}.wikipedia.org/w/api.php?{q}"))
        for pid, pg in data.get("query", {}).get("pages", {}).items():
            if "revisions" in pg:
                out[int(pid)] = int(pg["revisions"][0]["revid"])
        time.sleep(0.5)
    return out


def font_for(book, lang: str, split: str, rng: random.Random, font_split: str | None = None, match: str | None = None) -> tuple[dict | None, str]:
    from gen.ms_lines import font_root
    from gen.ms_text import LANGS

    group = LANGS[lang].group
    # a font file over 20 MB (the large Chinese families) stalls the browser when a whole article is set in it, so a row takes a smaller one
    fs = font_split or split  # a tune cut can draw its fonts from another split than its articles
    cands = [f for f in book.candidates(group, fs) if "Bold" not in f["file"] and (font_root() / f["file"]).stat().st_size < 20_000_000 and (not match or match in f["file"])]
    if not cands:
        cands, fs = [f for f in book.candidates(group, "dev") if "Bold" not in f["file"]], "dev"  # a script with no sealed font reuses the dev font
    return (rng.choice(sorted(cands, key=lambda f: f["file"])) if cands else None), fs


def web_cut(a) -> None:
    from gen.ms_lines import FontBook, font_root
    from gen.ms_text import LANGS
    from playwright.sync_api import sync_playwright

    base = _seed(a.seeds)
    out = Path(a.out).expanduser()
    book = FontBook()
    rows: dict[str, dict] = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        version = browser.version
        for lang in a.langs or list(LANGS):
            host = WIKI_HOST[lang]
            if (out / f"ms-{key(lang)}-web" / "manifest.json").exists() and json.loads((out / f"ms-{key(lang)}-web" / "manifest.json").read_text())["count"] >= a.target:
                continue
            ids = split_articles(lang, a.split)
            if lang in VARIANT:  # both Chinese rows come from one dump language; the two rows use disjoint articles
                ids = [p for p in ids if (p % 2 == 0) == (lang == "zh-Hans")]
            rng = random.Random(f"{base}:{lang}:web")
            rng.shuffle(ids)
            ids = ids[: a.articles * 3]
            revs = revisions(host, ids)
            name = f"ms-{key(lang)}-web"
            d = out / name
            if (d / "manifest.json").exists() and json.loads((d / "manifest.json").read_text())["count"] >= a.target:
                continue  # a cut that was interrupted resumes at the next unfinished row
            d.mkdir(parents=True, exist_ok=True)
            font, fsplit = font_for(book, lang, a.split, rng, a.font_split, a.font)
            entries, log, used = [], [], []
            for pid in ids:
                if len(entries) >= a.target or len(used) >= a.articles or pid not in revs:
                    continue
                q = {"oldid": revs[pid], "useskin": "vector-2022"}
                if lang in VARIANT:
                    q["variant"] = VARIANT[lang]
                url = f"https://{host}.wikipedia.org/w/index.php?{urllib.parse.urlencode(q)}"
                css = CHROME_CSS
                if font:
                    css = ("@font-face{font-family:'OneocrWeb';src:url('https://fonts.invalid/f.ttf') format('truetype')}"
                           "body,body *{font-family:'OneocrWeb',sans-serif !important}") + css
                entry = {"url": url, "viewport": [1100, 1400], "scale": 1, "scrolls": [0, 1, 2], "source": f"{host}.wikipedia.org", "css": css,
                         "min_words": 8 if lang in UNSPACED else a.min_words, "revision": revs[pid], "block_level": True, "max_partial": a.max_partial}
                ctx = browser.new_context(viewport={"width": 1100, "height": 1400}, device_scale_factor=1, reduced_motion="reduce", locale=host, bypass_csp=True)  # the encyclopedia's own content policy would refuse the pinned font
                if font:
                    data = (font_root() / font["file"]).read_bytes()
                    ctx.route("https://fonts.invalid/**", lambda route, _request, data=data: route.fulfill(status=200, body=data, content_type="font/ttf"))
                got = 0
                for k in range(3):
                    if len(entries) >= a.target or got >= a.per_article:
                        break
                    try:
                        e, why = realweb.capture_one(ctx, entry, k, d, f"{name.split('-', 1)[1]}-{len(entries):03d}", name)
                    except Exception as exc:  # noqa: BLE001 - one bad page must not stop the cut
                        e, why = None, f"{type(exc).__name__}: {str(exc)[:100]}"
                    log.append({"page_id": pid, "k": k, "result": why})
                    if e:
                        e.update(lang=lang, article_id=pid, font=font["file"] if font else None, font_split=fsplit)
                        entries.append(e)
                        got += 1
                ctx.close()
                used.append(pid)
            m = {"set": name, "lang": lang, "category": "web", "count": len(entries), "target": a.target, "chromium": version,
                 "font_split": fsplit, "articles_tried": used, "pages": entries, "log": log}
            (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n")
            rows[name] = len(entries)
            print(name, len(entries), "pages from", len(used), "articles", flush=True)
        browser.close()
    print(json.dumps(rows))


def finish(a) -> None:
    root = Path(a.root).expanduser()
    sets = {}
    from gen.ms_text import LANGS

    top = json.loads((root / "manifest.json").read_text()) if (root / "manifest.json").exists() else {}  # adds to a cut that already has its sets
    sets = top.get("sets", {})

    for mf in sorted(root.glob("ms-*/manifest.json")):
        m = json.loads(mf.read_text())
        sets[m["set"]] = {**sets.get(m["set"], {}), "lang": m["lang"], "script": LANGS[m["lang"]].script, "category": m["category"], "count": m["count"],
                          "font_split": m.get("font_split", "n/a")}
    top.update(name=a.name, split=a.split, sets=dict(sorted(sets.items())))
    (root / "manifest.json").write_text(json.dumps(top, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({n: s["count"] for n, s in sets.items()}))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("pdf-fetch")
    f.add_argument("--list", required=True)
    f.add_argument("--out", required=True)
    f.set_defaults(f=pdf_fetch)
    c = sub.add_parser("pdf-cut")
    c.add_argument("--pdfs", required=True)
    c.add_argument("--seeds", required=True)
    c.add_argument("--pdftruth", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--scan-per-doc", type=int, default=14)
    c.add_argument("--min-words", type=int, default=40)
    c.add_argument("--target", type=int, default=30)
    c.add_argument("--per-doc", type=int, default=4)
    c.set_defaults(f=pdf_cut)
    w = sub.add_parser("web-cut")
    w.add_argument("--split", choices=["dev", "sealed"], required=True)
    w.add_argument("--seeds", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--langs", nargs="*")
    w.add_argument("--articles", type=int, default=40)
    w.add_argument("--target", type=int, default=30)
    w.add_argument("--max-partial", type=int, default=0, help="partly covered words tolerated inside a page (left out of its truth)")
    w.add_argument("--per-article", type=int, default=2)
    w.add_argument("--font-split", choices=["train", "dev", "sealed", "heldout"], help="draw the page font from this split instead of the articles' split")
    w.add_argument("--font", help="only fonts whose file name contains this text")
    w.add_argument("--min-words", type=int, default=60, help="fewest words on a captured page (short-article editions need a lower bar)")
    w.set_defaults(f=web_cut)
    z = sub.add_parser("finish")
    z.add_argument("root")
    z.add_argument("--name", required=True)
    z.add_argument("--split", required=True)
    z.set_defaults(f=finish)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
