"""Multi-script page generator: HTML through Chromium with exact word and line boxes in logical order.

Pages in Arabic, Persian, Urdu, Hebrew (right to left), Hindi and the other Indic scripts, Korean, simplified and traditional Chinese and
Japanese (horizontal), and vertical Japanese and traditional Chinese (columns read right to left). Chromium shapes the text (HarfBuzz) and
runs the Unicode bidirectional algorithm, so the picture is what a browser or a PDF export shows; the truth is its own geometry:

  * every grapheme cluster of a text node gets its client rectangle from a DOM Range;
  * clusters on the same row (column, for vertical text) form a line; a line's text is its clusters in logical order, which is the order of
    the DOM text, and its box is the union of their rectangles;
  * a word is a whitespace-delimited token for scripts that separate words with spaces, and an `Intl.Segmenter` word (ICU's dictionary
    segmentation, pinned with the Chromium build) for Chinese and Japanese; a word that a line break cuts is one box per line.

Reading order is the document order: blocks as laid out in the HTML, which is logical order for right-to-left and vertical pages too
(a vertical page's DOM lists its columns right to left). The label text drops zero-width and bidi format characters (no ink).

Truth per page (`truth/<id>.json`, members follow the page model where they overlap): `lang`, `script`, `direction`, `vertical`, `blocks`
[ {index, kind, direction, vertical, lines:[ {text, box, words:[{text, box}]} ]} ], flat `lines` and `words` (with `block`, `line`), and the
generation parameters. `box` is [x0, y0, x1, y1] in image pixels; geometric degradations add `quad`.

    from pages import ms
    with ms.Renderer(tmp) as r: page = r.render(spec)   # spec from ms.plan_page(...)
"""

from __future__ import annotations

import html
import json
import os
import random
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from data import charset_ms
from gen import ms_text
from gen.ms_lines import FontBook
from gen.ms_text import LANGS, Corpus, label_of

HERE = Path(__file__).resolve().parents[1]
CSS_W, CSS_H = 794, 1123  # A4 at 96 CSS px per inch
DPR = 3.125  # 300 dpi
ROW_TOL = 0.5  # clusters whose centres differ by more than this share of their height are on different lines

EXTRACT_JS = """([unspaced, lang]) => {
  const root = document.querySelector('#page');
  const gseg = new Intl.Segmenter(lang, {granularity: 'grapheme'});
  const wseg = unspaced ? new Intl.Segmenter(lang, {granularity: 'word'}) : null;
  const out = [];
  const tw = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let nd = tw.nextNode(); nd; nd = tw.nextNode()) {
    const el = nd.parentElement.closest('[data-b]');
    if (!el || !nd.data.trim()) continue;
    const cl = [];
    for (const g of gseg.segment(nd.data)) {
      const s = g.index, e = s + g.segment.length;
      const sp = /^\\s+$/.test(g.segment);
      const r = document.createRange(); r.setStart(nd, s); r.setEnd(nd, e);
      const rs = [...r.getClientRects()].filter(q => q.width > 0 && q.height > 0);
      const c = {t: g.segment, s: s, sp: sp};
      if (rs.length && !sp) {
        c.x0 = Math.min(...rs.map(q => q.left)); c.y0 = Math.min(...rs.map(q => q.top));
        c.x1 = Math.max(...rs.map(q => q.right)); c.y1 = Math.max(...rs.map(q => q.bottom));
      }
      cl.push(c);
    }
    let words = null;
    if (unspaced) {
      words = [];
      for (const w of wseg.segment(nd.data)) if (w.isWordLike) words.push([w.index, w.index + w.segment.length]);
    }
    out.push({b: +el.dataset.b, kind: el.dataset.kind, dir: getComputedStyle(el).direction, latin: el.dataset.latin === '1',
              vertical: getComputedStyle(el).writingMode.startsWith('vertical'), cl: cl, words: words});
  }
  return out;
}"""


@dataclass
class PageSpec:
    lang: str
    layout: str            # plain | two_col | table | form | vertical | mixed
    font: dict             # manifest entry of the body font
    bold_font: dict | None
    size_pt: float
    line_height: float
    seed: int
    blocks: list[dict]     # {kind: h|p|li|cell..., text: str, ...}
    params: dict


def font_face(entry: dict, family: str, weight: str) -> str:
    return (f"@font-face{{font-family:'{family}';src:url('{(Path(os.environ['ONEOCR_FONT_ROOT']) / entry['file']).as_uri()}');"
            f"font-weight:{weight};}}")


def pick_fonts(book: FontBook, lang, split: str, rng: random.Random, need: set[int]) -> tuple[dict, dict | None]:
    cands = [f for f in book.candidates(lang.group, split) if need - {ord(" ")} <= book.coverage(f["file"]) | {ord(c) for c in ms_text.FORMAT_CHARS}]
    if not cands:
        raise RuntimeError(f"no {split} font for {lang.code} covering the page text")
    f = rng.choice(cands)
    fam = [c for c in cands if c["family"] == f["family"]]
    bold = next((c for c in fam if "Bold" in c["file"] and "Semi" not in c["file"] and "Extra" not in c["file"]), None)
    regular = next((c for c in fam if "Regular" in c["file"] or "[" in c["file"]), f)
    return regular, bold


def paragraph(rng: random.Random, corpus: Corpus, lo: int, hi: int) -> str:
    for _ in range(200):
        p = rng.choice(corpus.paras)
        if lo <= len(p) <= hi and all(c in corpus.charset or c in ms_text.FORMAT_CHARS for c in p):
            return p
    # fall back: cut a long paragraph
    p = rng.choice([q for q in corpus.paras if len(q) > lo])
    return p[:hi]


def sanitize(text: str, charset: set[str]) -> str:
    return "".join(c for c in text if c in charset or c in ms_text.FORMAT_CHARS)


def plan_page(lang_code: str, layout: str, split_texts: str, split_fonts: str, seed: int, corpus: Corpus, book: FontBook,
              latin: list[str] | None = None) -> PageSpec:
    """`latin` (paragraphs of English prose) is required by the two bilingual layouts: `bilingual` is a page of the language with an English
    title and abstract block under it; `bilingual_rev` is an English page with a block of the language (a heading and paragraphs, or a table).
    Blocks of English carry `latin: True`; the page's language and direction stay those of the language, English blocks are set left to right."""
    lang = LANGS[lang_code]
    rng = random.Random(f"{seed}/{lang_code}/{layout}")
    vertical = layout == "vertical"
    size = rng.uniform(9.5, 13.0) if not vertical else rng.uniform(11.0, 15.0)
    lh = rng.uniform(1.35, 1.8) if not vertical else rng.uniform(1.7, 2.1)
    blocks: list[dict] = []
    nblocks = rng.randint(6, 14) if layout != "table" else 1
    if layout in ("plain", "two_col", "mixed", "vertical"):
        blocks.append({"kind": "h", "text": paragraph(rng, corpus, 4, 28)})
        for _ in range(nblocks):
            if rng.random() < 0.12:
                blocks.append({"kind": "h2", "text": paragraph(rng, corpus, 4, 24)})
            kind = "li" if rng.random() < 0.1 else "p"
            t = paragraph(rng, corpus, 60, 520 if layout != "vertical" else 260)
            if layout == "mixed":
                t = insert_latin(rng, t, lang)
            elif rng.random() < 0.25:
                t = ms_text.to_digits(t, lang.digit_style, 1.0, rng)
            blocks.append({"kind": kind, "text": t})
    elif layout in ("bilingual", "bilingual_rev"):
        assert latin, "the bilingual layouts need English paragraphs"

        def en(kind: str, lo: int, hi: int) -> dict:
            for _ in range(200):
                t = rng.choice(latin)
                if lo <= len(t) <= hi:
                    return {"kind": kind, "text": t, "latin": True}
            return {"kind": kind, "text": rng.choice(latin)[:hi], "latin": True}

        if layout == "bilingual":
            blocks.append({"kind": "h", "text": paragraph(rng, corpus, 4, 28)})
            for _ in range(rng.randint(2, 4)):
                blocks.append({"kind": "p", "text": paragraph(rng, corpus, 80, 300)})
            blocks.append(en("h2", 30, 90))
            for _ in range(rng.randint(1, 2)):
                blocks.append(en("p", 150, 450))
        else:
            blocks.append(en("h", 30, 90))
            for _ in range(rng.randint(2, 3)):
                blocks.append(en("p", 150, 450))
            blocks.append({"kind": "h2", "text": paragraph(rng, corpus, 4, 24)})
            if rng.random() < 0.5:
                cols = rng.randint(3, 4)
                blocks.append({"kind": "table", "header": [paragraph(rng, corpus, 3, 12) for _ in range(cols)],
                               "rows": [[paragraph(rng, corpus, 3, 16) for _ in range(cols)] for _ in range(rng.randint(4, 8))]})
            else:
                for _ in range(rng.randint(2, 4)):
                    blocks.append({"kind": "p", "text": paragraph(rng, corpus, 60, 300)})
    elif layout == "table":
        cols = rng.randint(3, 6)
        rows = rng.randint(10, 24)
        header = [paragraph(rng, corpus, 3, 16) for _ in range(cols)]
        body = []
        for _ in range(rows):
            row = [paragraph(rng, corpus, 3, 22)] + [ms_text.number_text(rng, lang) for _ in range(cols - 1)]
            body.append(row)
        blocks.append({"kind": "table", "header": header, "rows": body})
        blocks.insert(0, {"kind": "h", "text": paragraph(rng, corpus, 4, 28)})
    elif layout == "form":
        rows = rng.randint(8, 18)
        blocks.append({"kind": "h", "text": paragraph(rng, corpus, 4, 28)})
        for _ in range(rows):
            blocks.append({"kind": "kv", "key": paragraph(rng, corpus, 3, 18), "value": ms_text.number_text(rng, lang) if rng.random() < 0.6 else paragraph(rng, corpus, 4, 30)})
    else:
        raise ValueError(layout)
    cs = corpus.charset
    flat = ""
    for b in blocks:
        if b.get("latin"):
            flat += b["text"]
            continue
        for k in ("text", "key", "value"):
            if k in b:
                b[k] = sanitize(b[k], cs)
                flat += b[k]
        for k in ("header",):
            if k in b:
                b[k] = [sanitize(x, cs) for x in b[k]]
                flat += "".join(b[k])
        if "rows" in b:
            b["rows"] = [[sanitize(x, cs) for x in r] for r in b["rows"]]
            flat += "".join("".join(r) for r in b["rows"])
    need = {ord(c) for c in flat}
    font, bold = pick_fonts(book, lang, split_fonts, rng, need)
    return PageSpec(lang_code, layout, font, bold, size, lh, seed, blocks,
                    {"columns": 2 if layout == "two_col" else 1, "justify": rng.random() < 0.3, "margin_mm": round(rng.uniform(14, 28), 1),
                     "ink": rng.choice([0, 0, 17, 34]), "table_rules": rng.random() < 0.7})


def insert_latin(rng: random.Random, text: str, lang) -> str:
    words = text.split(" ") if lang.spaced else list(text)
    for _ in range(rng.randint(2, 6)):
        tok = rng.choice(ms_text.LATIN_WORDS) if rng.random() < 0.65 else ms_text.number_text(rng, ms_text.Lang(**{**lang.__dict__, "digit_style": None}))
        words.insert(rng.randrange(0, len(words) + 1), tok)
    return " ".join(words) if lang.spaced else "".join(words)


def build_html(spec: PageSpec, keep: int | None = None) -> tuple[str, int]:
    lang = LANGS[spec.lang]
    vertical = spec.layout == "vertical"
    rtl = lang.rtl
    blocks = spec.blocks if keep is None else spec.blocks[:keep]
    faces = font_face(spec.font, "F", "100 900" if "[" in spec.font["file"] else "400")
    if spec.bold_font:
        faces += font_face(spec.bold_font, "F", "700")
    px = spec.size_pt * 96 / 72
    m = spec.params["margin_mm"] * 96 / 25.4
    parts: list[str] = []
    n = 0

    def blk(kind: str, text: str, tag: str = "p", extra: str = "", latin: bool = False) -> str:
        nonlocal n
        n += 1
        if latin:
            extra += ' data-latin="1" lang="en" dir="ltr" style="text-align:left"'
        return f'<{tag} data-b="{n}" data-kind="{kind}"{extra}>{html.escape(text)}</{tag}>'

    for b in blocks:
        k = b["kind"]
        if k == "h":
            parts.append(blk("heading", b["text"], "h1", latin=b.get("latin", False)))
        elif k == "h2":
            parts.append(blk("heading", b["text"], "h2", latin=b.get("latin", False)))
        elif k == "p":
            parts.append(blk("paragraph", b["text"], latin=b.get("latin", False)))
        elif k == "li":
            parts.append(blk("list", b["text"], "p", ' class="li"'))
        elif k == "kv":
            n += 1
            kb = n
            n += 1
            parts.append(f'<div class="kv"><span data-b="{kb}" data-kind="key">{html.escape(b["key"])}</span>'
                         f'<span data-b="{n}" data-kind="value">{html.escape(b["value"])}</span></div>')
        elif k == "table":
            rows = []
            hdr = []
            for c in b["header"]:
                n += 1
                hdr.append(f'<th data-b="{n}" data-kind="cell">{html.escape(c)}</th>')
            rows.append("<tr>" + "".join(hdr) + "</tr>")
            for r in b["rows"]:
                cells = []
                for c in r:
                    n += 1
                    cells.append(f'<td data-b="{n}" data-kind="cell">{html.escape(c)}</td>')
                rows.append("<tr>" + "".join(cells) + "</tr>")
            parts.append("<table>" + "".join(rows) + "</table>")
    ink = spec.params["ink"]
    cols = spec.params["columns"]
    wm = "writing-mode:vertical-rl;text-orientation:mixed;" if vertical else ""
    size_css = f"width:{CSS_W}px;height:{CSS_H}px;" if vertical else f"width:{CSS_W}px;min-height:{CSS_H}px;"
    css = f"""
{faces}
html,body{{margin:0;background:#fff}}
#page{{box-sizing:border-box;{size_css}padding:{m}px;font-family:'F',sans-serif;font-size:{px}px;line-height:{spec.line_height};
  color:rgb({ink},{ink},{ink});direction:{'rtl' if rtl else 'ltr'};{wm}overflow:visible;
  {'column-count:2;column-gap:%dpx;' % int(m) if cols == 2 else ''}
  {'text-align:justify;' if spec.params['justify'] and lang.spaced else ''}font-kerning:normal;line-break:strict}}
h1{{font-size:1.5em;font-weight:700;margin:0 0 .6em}} h2{{font-size:1.2em;font-weight:700;margin:.6em 0 .4em}}
p{{margin:0 0 {'0' if vertical else '.7em'};{'margin-left:1em;' if vertical else ''}}} p.li{{padding-inline-start:1.2em}}
.kv{{display:flex;justify-content:space-between;gap:2em;border-bottom:1px solid #ccc;padding:.25em 0}}
table{{border-collapse:collapse;width:100%;margin:.5em 0}} th,td{{padding:.3em .5em;text-align:start;
  {'border:1px solid #888;' if spec.params['table_rules'] else ''}}} th{{font-weight:700;background:#eee}}
"""
    return (f'<!doctype html><html lang="{lang.tag}" dir="{"rtl" if rtl else "ltr"}"><head><meta charset="utf-8"><style>{css}</style></head>'
            f'<body><div id="page">{"".join(parts)}</div></body></html>'), n


class Renderer:
    def __init__(self, tmp: Path):
        from playwright.sync_api import sync_playwright

        self.tmp = tmp = tmp.resolve()
        tmp.mkdir(parents=True, exist_ok=True)
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(args=["--font-render-hinting=none", "--disable-lcd-text", "--force-color-profile=srgb", "--disable-gpu"])
        self.ctx = self.browser.new_context(viewport={"width": CSS_W, "height": CSS_H}, device_scale_factor=DPR)
        self.page = self.ctx.new_page()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.browser.close()
        self.pw.stop()

    def version(self) -> str:
        return self.browser.version

    def fits(self, spec: PageSpec, keep: int) -> bool:
        doc, _ = build_html(spec, keep)
        p = self.tmp / "p.html"
        p.write_text(doc, encoding="utf-8")
        self.page.goto(p.as_uri())
        self.page.evaluate("document.fonts.ready")
        return self.page.evaluate("""() => { const e = document.querySelector('#page');
            return e.scrollHeight <= %d + 1 && e.scrollWidth <= %d + 1 && (getComputedStyle(e).writingMode.startsWith('vertical') ?
            [...e.querySelectorAll('[data-b]')].every(q => q.getBoundingClientRect().left >= 0) : true); }""" % (CSS_H, CSS_W))

    def render(self, spec: PageSpec) -> tuple[Image.Image, dict]:
        lang = LANGS[spec.lang]
        keep = len(spec.blocks)
        while keep > 2 and not self.fits(spec, keep):
            keep -= 1  # drop trailing blocks until the page fits
        if keep <= 2 and not self.fits(spec, keep):
            raise RuntimeError("page does not fit")
        doc, _ = build_html(spec, keep)
        p = self.tmp / "p.html"
        p.write_text(doc, encoding="utf-8")
        self.page.goto(p.as_uri())
        self.page.evaluate("document.fonts.ready")
        loaded = self.page.evaluate("[...document.fonts].filter(f=>f.status==='loaded').length")
        if not loaded:
            raise RuntimeError("font did not load")
        raw = self.page.evaluate(EXTRACT_JS, [not lang.spaced, lang.tag])
        png = self.page.locator("#page").screenshot(type="png")
        img = Image.open(__import__("io").BytesIO(png)).convert("L")
        if img.size != (round(CSS_W * DPR), round(CSS_H * DPR)):
            img = img.crop((0, 0, round(CSS_W * DPR), round(CSS_H * DPR)))
        truth = assemble(raw, spec, lang, keep)
        return img, truth


def assemble(raw: list[dict], spec: PageSpec, lang, keep: int) -> dict:
    """Lines and words from the browser's cluster rectangles (CSS px -> image px)."""
    blocks, flat_lines, flat_words = [], [], []
    page_vertical = spec.layout == "vertical"
    for node in raw:
        cl = node["cl"]
        vertical = node["vertical"]
        ink = [c for c in cl if "x0" in c]
        if not ink:
            continue
        lines: list[list[int]] = []
        cur_c = None
        for i, c in enumerate(cl):
            if "x0" not in c:
                continue
            cx, cy = (c["x0"] + c["x1"]) / 2, (c["y0"] + c["y1"]) / 2
            size = (c["x1"] - c["x0"]) if vertical else (c["y1"] - c["y0"])
            pos = cx if vertical else cy
            if cur_c is None or abs(pos - cur_c[0]) > ROW_TOL * max(size, cur_c[1]):
                lines.append([])
                cur_c = [pos, size]
            lines[-1].append(i)
        # word spans over cluster indices
        starts = {}
        off = 0
        for i, c in enumerate(cl):
            starts[i] = c["s"]
        if node["words"] is not None:
            spans = []
            for ws, we in node["words"]:
                idx = [i for i, c in enumerate(cl) if ws <= c["s"] < we and "x0" in c]
                if idx:
                    spans.append(idx)
        else:
            spans, run = [], []
            for i, c in enumerate(cl):
                if c["sp"]:
                    if run:
                        spans.append(run)
                    run = []
                elif "x0" in c:
                    run.append(i)
                else:
                    run.append(i)  # zero-width mark inside a word
            if run:
                spans.append(run)
        blk_lines = []
        line_of = {}
        for li, idxs in enumerate(lines):
            for i in idxs:
                line_of[i] = li
        for li, idxs in enumerate(lines):
            boxes = [cl[i] for i in idxs]
            box = [min(b["x0"] for b in boxes), min(b["y0"] for b in boxes), max(b["x1"] for b in boxes), max(b["y1"] for b in boxes)]
            lo, hi = idxs[0], idxs[-1]
            text = "".join(c["t"] for c in cl[lo:hi + 1])
            blk_lines.append({"text": label_of(text).strip(), "box": box, "words": []})
        for span in spans:
            by_line: dict[int, list[int]] = {}
            for i in span:
                if i in line_of:
                    by_line.setdefault(line_of[i], []).append(i)
            for li, idxs in sorted(by_line.items()):
                boxes = [cl[i] for i in idxs if "x0" in cl[i]]
                if not boxes:
                    continue
                t = label_of("".join(cl[i]["t"] for i in idxs))
                if not t.strip():
                    continue
                blk_lines[li]["words"].append({"text": t, "box": [min(b["x0"] for b in boxes), min(b["y0"] for b in boxes),
                                                                  max(b["x1"] for b in boxes), max(b["y1"] for b in boxes)]})
        bidx = len(blocks)
        for li, ln in enumerate(blk_lines):
            ln["box"] = [round(v * DPR, 1) for v in ln["box"]]
            for w in ln["words"]:
                w["box"] = [round(v * DPR, 1) for v in w["box"]]
                flat_words.append({"text": w["text"], "box": w["box"], "block": bidx, "line": len(flat_lines)})
            flat_lines.append({"text": ln["text"], "box": ln["box"], "block": bidx, "words": len(ln["words"])})
        block = {"index": bidx, "kind": node["kind"], "direction": "rtl" if node["dir"] == "rtl" else "ltr", "vertical": vertical,
                 "lines": blk_lines}
        if node.get("latin"):
            block["latin"] = True  # a block of English on a page of another language (bilingual layouts)
        blocks.append(block)
    text = "\n".join(l["text"] for b in blocks for l in b["lines"] if l["text"])
    return {"lang": spec.lang, "script": lang.script, "direction": "rtl" if lang.rtl else "ltr", "vertical": page_vertical,
            "layout": spec.layout, "spaced": lang.spaced, "width": round(CSS_W * DPR), "height": round(CSS_H * DPR), "dpi": 300,
            "font": spec.font["file"], "font_family": spec.font["family"], "font_size_pt": round(spec.size_pt, 2), "kept_blocks": keep,
            "blocks": blocks, "lines": flat_lines, "words": flat_words, "text": text + "\n"}


def overlay(img: Image.Image, truth: dict) -> Image.Image:
    """The page with its word boxes (blue) and line boxes (red) drawn, for looking at a sample before generating at scale."""
    from PIL import ImageDraw

    im = img.convert("RGB")
    d = ImageDraw.Draw(im)
    for ln in truth["lines"]:
        d.rectangle(ln["box"], outline=(220, 0, 0), width=2)
    for w in truth["words"]:
        d.rectangle(w["box"], outline=(0, 90, 255), width=1)
    return im


if __name__ == "__main__":
    import sys

    lang, layout, split, seed, out = sys.argv[1:6]
    L = LANGS[lang]
    corpus = Corpus(L, split)
    book = FontBook()
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    with Renderer(outp / "tmp") as r:
        spec = plan_page(lang, layout, split, split, int(seed), corpus, book)
        img, truth = r.render(spec)
    img.save(outp / f"{lang}-{layout}-{seed}.png")
    overlay(img, truth).resize((img.width // 2, img.height // 2)).save(outp / f"{lang}-{layout}-{seed}-boxes.png")
    (outp / f"{lang}-{layout}-{seed}.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(truth["lines"]), "lines", len(truth["words"]), "words", truth["font"])
