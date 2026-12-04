"""Arabic-script text lines rendered the way a browser renders web text, with exact truth.

Why: the family recognizers are trained on lines drawn by Pillow/Raqm and degraded on the GPU. A page rendered by Chromium differs in
ways that matter for Arabic: the browser's own shaping and hinting at small sizes, fractional device-pixel ratios, CSS weights, light and
dark themes, and anti-aliasing that thins the one-pixel dots which separate many letters. This generator sets lines of the training
corpus in a page, screenshots it, and cuts one crop per line the way the library's line finder does (ink box plus margins, scaled to the
model height). Same idea as gen/ui_lines.py for Latin interface text.

Truth: the label of a line is the string the generator wrote into the DOM, with its zero-width and bidi format characters removed
(gen.ms_text.label_of). A line is kept only when the browser reads back exactly that text on one unwrapped line. No model and no OCR
reads an image. Fonts: the licence-checked families of data/fonts_ms.yaml for the chosen split (training or development fonts);
text: the Wikipedia articles of the chosen split (gen.ms_text.Corpus), so train and dev share neither font nor article.

    uv run python -m gen.web_ms_lines CONFIG OUT SET [SET ...]      # packs OUT/<set>[-sNN]/{clean.u8,labels.jsonl,RUN.json}
    uv run python -m gen.web_ms_lines sheet OUT SET [N]              # contact sheet OUT/<set>/sheet.png

Packs use the line-pack layout of gen.ms_lines (rows of 48 px height concatenated in clean.u8; labels in logical order), plus
"natural": true, because these crops already carry their own rendering and the trainer must not degrade them again.
Needs ONEOCR_FONT_ROOT, ONEOCR_TEXT_ROOT and a Chromium for Playwright (PLAYWRIGHT_BROWSERS_PATH or ONEOCR_CHROMIUM).
Line `i` of a set depends only on the config seed, the set name and the page index `i // rows_per_page`.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import multiprocessing as mp
import os
import random
import sys
import unicodedata
from pathlib import Path

import numpy as np
import yaml
from fontTools.ttLib import TTFont
from PIL import Image

from data import charset_ms
from gen import ms_text
from gen.ms_lines import HEIGHT, FontBook, font_root, sha_file
from gen.ms_text import LANGS, Corpus, label_of
from gen.ui_lines import contrast, luminance, pick_colors

HERE = Path(__file__).resolve().parents[1]
_W: dict = {}


def weight_range(rel: str) -> tuple[int, int] | None:
    """(min, max) of the weight axis for a variable font, None for a static file (a browser would fake bold on it)."""
    f = TTFont(font_root() / rel, lazy=True)
    try:
        if "fvar" in f:
            for ax in f["fvar"].axes:
                if ax.axisTag == "wght":
                    return int(ax.minValue), int(ax.maxValue)
    finally:
        f.close()
    return None


def _init(cfg_path: str, set_name: str, pack_dir: str):
    from playwright.sync_api import sync_playwright

    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    spec = cfg["sets"][set_name]
    lang = LANGS[spec["lang"]]
    book = FontBook()
    skip = set(spec.get("exclude_families", []))  # e.g. Nastaliq faces for Arabic and Persian text, which web pages do not set in them
    cands = [f for f in book.candidates(lang.group, spec["fonts"]) if f["family"] not in skip]
    wr = {f["file"]: weight_range(f["file"]) for f in cands}
    pw = sync_playwright().start()
    _W.update(cfg=cfg, spec=spec, lang=lang, name=set_name, book=book, cands=cands, wr=wr, corpus=Corpus(lang, spec["texts"]), pw=pw, browsers={},
              charset=set(charset_ms.load(HERE / "data" / f"charset-{lang.family}-v1.txt")[1:]))


def _browser(aa: str):
    if aa not in _W["browsers"]:
        args = ["--enable-lcd-text" if aa == "subpixel" else "--disable-lcd-text"]
        _W["browsers"][aa] = _W["pw"].chromium.launch(args=args, executable_path=os.environ.get("ONEOCR_CHROMIUM") or None)
    return _W["browsers"][aa]


JS_READ = r"""() => [...document.querySelectorAll('.row')].map(r => {
  const l = r.querySelector('.line'), rr = r.getBoundingClientRect(), lr = l.getBoundingClientRect();
  const cs = getComputedStyle(l);
  return {text: l.textContent, row: [rr.left, rr.top, rr.right, rr.bottom], line: [lr.left, lr.top, lr.right, lr.bottom],
          fits: l.scrollWidth <= r.clientWidth, fontSize: parseFloat(cs.fontSize)};
})"""


def plan_row(rng: random.Random) -> dict | None:
    cfg, spec, lang, corpus = _W["cfg"], _W["spec"], _W["lang"], _W["corpus"]
    mix = cfg["mixes"][spec["mix"]]
    drawn, kind = ms_text.sample_line(rng, corpus, mix)
    drawn = unicodedata.normalize("NFC", drawn)
    label = label_of(drawn)
    if not label or any(c not in _W["charset"] for c in label) or len(label) > spec.get("max_chars", 80):
        return None
    cps = {ord(c) for c in drawn} - {0x20}
    fonts = [f for f in _W["cands"] if cps - {ord(c) for c in ms_text.FORMAT_CHARS} <= _W["book"].coverage(f["file"])]
    if not fonts:
        return None
    f = rng.choice(fonts)
    wr = _W["wr"][f["file"]]
    weight = 400
    if wr and rng.random() < cfg["p_weight_variety"]:
        weight = rng.choice([w for w in (300, 400, 500, 600, 700) if wr[0] <= w <= wr[1]] or [400])
    px = float(rng.choice(cfg["css_px"])) * rng.uniform(0.96, 1.04)
    bg, fg, theme = pick_colors(np.random.default_rng(rng.getrandbits(32)), cfg)
    return {"drawn": drawn, "label": label, "kind": kind, "font": f, "weight": weight, "px": round(px, 2), "bg": bg, "fg": fg, "theme": theme,
            "pad": [round(rng.uniform(*cfg["pad_y"]), 1), round(rng.uniform(*cfg["pad_x"]), 1)], "sep": rng.random() < cfg["p_rule"],
            "gap": round(rng.uniform(*cfg["gap_y"]), 1), "gapcolor": [rng.randrange(256) for _ in range(3)],
            "underline": rng.random() < cfg["p_underline"], "seed": rng.getrandbits(31)}


def render_page(page_idx: int) -> tuple[list[dict], dict]:
    cfg, spec, lang, name = _W["cfg"], _W["spec"], _W["lang"], _W["name"]
    rng = random.Random(f"{cfg['seed']}/{name}/{page_idx}")
    dpr = float(rng.choice(cfg["dpr"]))
    aa = rng.choices(list(cfg["aa"]), list(cfg["aa"].values()))[0]
    drops = {"text": 0, "read": 0, "layout": 0, "ink": 0, "width": 0}
    plan: list[dict] = []
    guard = 0
    while len(plan) < cfg["rows_per_page"] and guard < cfg["rows_per_page"] * 30:
        guard += 1
        r = plan_row(rng)
        if r is None:
            drops["text"] += 1
        else:
            plan.append(r)
    faces = {r["font"]["file"]: r["font"] for r in plan}
    css, fam_of = [], {}
    for k, (rel, f) in enumerate(sorted(faces.items())):
        fam_of[rel] = f"f{k}"
        wr = _W["wr"][rel]
        css.append(f"@font-face{{font-family:'f{k}';src:url('{(font_root() / rel).as_uri()}');font-weight:{f'{wr[0]} {wr[1]}' if wr else 'normal'};}}")
    body = []
    for i, r in enumerate(plan):
        style = (f"background:rgb{tuple(r['bg'])};color:rgb{tuple(r['fg'])};padding:{r['pad'][0]}px {r['pad'][1]}px;"
                 f"font:{r['weight']} {r['px']}px/normal '{fam_of[r['font']['file']]}';{'text-decoration:underline;' if r['underline'] else ''}")
        body.append(f'<div class="row" style="{style}"><div class="line" dir="rtl" lang="{lang.tag}">{html.escape(r["drawn"])}</div></div>')
        if r["sep"]:
            body.append('<div style="height:1px;background:#8884"></div>')
        body.append(f'<div style="height:{r["gap"]}px;background:rgb{tuple(r["gapcolor"])}"></div>')
    pw = cfg["page_width"]
    doc = (f"<!doctype html><meta charset=utf-8><style>{''.join(css)}html,body{{margin:0;background:#fff}}"
           f".row{{width:{pw}px;box-sizing:border-box;overflow:hidden;text-align:right}}.line{{display:inline-block;white-space:pre}}</style>"
           f"<body><div style='height:20px'></div>{''.join(body)}<div style='height:20px'></div></body>")
    ctx = _browser(aa).new_context(device_scale_factor=dpr, viewport={"width": pw, "height": 800})
    page = ctx.new_page()
    page.set_content(doc)
    page.evaluate("document.fonts.ready.then(() => true)")
    read = page.evaluate(JS_READ)
    png = page.screenshot(full_page=True)
    ctx.close()
    img = Image.open(io.BytesIO(png)).convert("RGB")
    arr = np.asarray(img)
    gray = np.asarray(img.convert("L"))
    rows = []
    for j, (r, d) in enumerate(zip(plan, read, strict=True)):
        if not d["fits"] or label_of(d["text"]) != r["label"]:
            drops["read"] += 1
            continue
        if d["line"][3] - d["line"][1] > 2.4 * r["px"]:  # wrapped or stacked
            drops["layout"] += 1
            continue
        inset = int(np.ceil(dpr)) + 1
        x0, y0, x1, y1 = (int(round(v * dpr)) for v in d["row"])
        x0, y0, x1, y1 = x0 + inset, y0 + inset, min(x1, arr.shape[1]) - inset, min(y1, arr.shape[0]) - inset
        reg = gray[y0:y1, x0:x1].astype(np.float32)
        if reg.size == 0 or min(reg.shape) < 4:
            drops["ink"] += 1
            continue
        bgl = float(np.median(np.concatenate([reg[0], reg[-1], reg[:, 0], reg[:, -1]])))
        step = abs(255.0 * (luminance(r["fg"]) ** 0.4545 - luminance(r["bg"]) ** 0.4545))
        ys, xs = np.nonzero(np.abs(reg - bgl) > max(10.0, 0.25 * step))
        if len(ys) < 6:
            drops["ink"] += 1
            continue
        ix0, ix1, iy0, iy1 = xs.min() + x0, xs.max() + 1 + x0, ys.min() + y0, ys.max() + 1 + y0
        h = iy1 - iy0
        if h < cfg["min_ink_h"]:
            drops["ink"] += 1
            continue
        crng = np.random.default_rng([r["seed"]])
        broad = crng.random() < cfg["p_broad"]
        vm = [crng.uniform(0.0, 0.45) if broad else crng.uniform(0.18, 0.32) for _ in range(2)]
        hm = [crng.uniform(0.05, 1.0) if broad else crng.uniform(0.35, 0.65) for _ in range(2)]
        cx0, cx1 = max(0, int(round(ix0 - hm[0] * h))), min(arr.shape[1], int(round(ix1 + hm[1] * h)))
        cy0, cy1 = max(0, int(round(iy0 - vm[0] * h))), min(arr.shape[0], int(round(iy1 + vm[1] * h)))
        crop = img.crop((cx0, cy0, cx1, cy1)).convert("L")
        ow = max(8, round(crop.width * HEIGHT / crop.height))
        if ow > cfg["max_width"]:
            drops["width"] += 1
            continue
        small = np.asarray(crop.resize((ow, HEIGHT), Image.BICUBIC), np.uint8)  # reducing bicubic widens its kernel: an antialiased scale
        rows.append({"idx": page_idx * cfg["rows_per_page"] + j, "pix": small, "label": r["label"], "drawn": r["drawn"], "kind": r["kind"],
                     "family": r["font"]["family"], "file": r["font"]["file"], "dpr": dpr, "aa": aa, "css_px": r["px"], "weight": r["weight"],
                     "theme": r["theme"], "contrast": round(contrast(r["fg"], r["bg"]), 2), "ink_h": int(h)})
    return rows, drops


def run_pages(pages: list[int]):
    out, drops = [], {}
    for p in pages:
        r, d = render_page(p)
        out += r
        for k, v in d.items():
            drops[k] = drops.get(k, 0) + v
    return out, drops


def build(cfg_path: str, out: Path, only: set[str]) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    shard = int(cfg.get("shard", 20000))
    for name, spec in cfg["sets"].items():
        if only and name not in only:
            continue
        n_all = int(os.environ.get("WEB_N", spec["n"]))
        per_page = int(cfg["rows_per_page"] * cfg["expected_keep"])
        n_pages = -(-n_all // per_page)
        pages_per_shard = -(-shard // per_page)
        for k, lo in enumerate(range(0, n_pages, pages_per_shard)):
            pack = f"{name}-s{k:02d}" if n_pages > pages_per_shard else name
            if (out / pack / "RUN.json").exists():
                print(pack, "done already", flush=True)
                continue
            build_pack(cfg, cfg_path, name, pack, spec, range(lo, min(lo + pages_per_shard, n_pages)), out)


def build_pack(cfg, cfg_path, name, pack, spec, pages: range, out: Path) -> None:
    lang = LANGS[spec["lang"]]
    d = out / pack
    d.mkdir(parents=True, exist_ok=True)
    chunks = [list(range(s, min(s + 4, pages.stop))) for s in range(pages.start, pages.stop, 4)]
    drops: dict[str, int] = {}
    with mp.get_context("spawn").Pool(int(os.environ.get("WEB_JOBS", "8")), initializer=_init, initargs=(cfg_path, name, str(d))) as pool, \
            open(d / "clean.u8", "wb") as binf, open(d / "labels.jsonl", "w", encoding="utf-8") as lab:
        off, done = 0, 0
        for res, dr in pool.imap(run_pages, chunks):  # ordered: the pack is the same whatever the worker count
            for k, v in dr.items():
                drops[k] = drops.get(k, 0) + v
            for r in res:
                pix = r.pop("pix")
                raw = pix.tobytes()
                binf.write(raw)
                row = {"id": f"{name}-{r['idx']:07d}", "text": r["label"], "w": pix.shape[1], "h": HEIGHT, "off": off, "font": r["file"],
                       "sha256": hashlib.sha256(raw).hexdigest(), "lang": lang.code, "script": lang.script, "rtl": lang.rtl, "vertical": False,
                       "family": r["family"], "src": r["kind"], "fonts": spec["fonts"], "texts": spec["texts"], "natural": True,
                       **{k: r[k] for k in ("dpr", "aa", "css_px", "weight", "theme", "contrast", "ink_h")}}
                if r["drawn"] != r["label"]:
                    row["drawn"] = r["drawn"]
                lab.write(json.dumps(row, ensure_ascii=False) + "\n")
                off += len(raw)
                done += 1
    (d / "RUN.json").write_text(json.dumps({"config": os.path.basename(cfg_path), "seed": cfg["seed"], "set": name, "pack": pack, "spec": spec,
                                            "lines": done, "dropped": drops, "pack_sha256": sha_file(d / "clean.u8"),
                                            "labels_sha256": sha_file(d / "labels.jsonl"),
                                            "label_provenance": "exact-truth synthetic: text written into the DOM by the generator and read back; "
                                                                "no model or OCR output"}, indent=1, ensure_ascii=False) + "\n")
    print(f"{pack}: {done} lines, dropped {drops}", flush=True)


def sheet(out: Path, name: str, n: int = 40) -> None:
    d = out / name
    rows = [json.loads(line) for line in (d / "labels.jsonl").read_text(encoding="utf-8").splitlines()][:n]
    mm = np.memmap(d / "clean.u8", dtype=np.uint8, mode="r")
    width = 1100
    canvas = Image.new("L", (width, (HEIGHT + 6) * len(rows)), 255)
    y = 0
    for r in rows:
        im = Image.fromarray(np.array(mm[r["off"]:r["off"] + r["h"] * r["w"]]).reshape(r["h"], r["w"]))
        canvas.paste(im.crop((0, 0, min(width, im.width), im.height)), (0, y))
        y += HEIGHT + 6
    canvas.save(d / "sheet.png")
    (d / "sheet.txt").write_text("\n".join(f"{i}\t{r['family']}\tdpr{r['dpr']} {r['css_px']}px w{r['weight']} {r['theme']}\t{r['text']}"
                                           for i, r in enumerate(rows)) + "\n", encoding="utf-8")


def materialize(packs: Path, out: Path, which: str) -> None:
    """Dev or calibration crops as PNGs in the layout eval.ms_lines.DevSet reads (one directory per language), so every model reads the same pixels."""
    from data.visual_order import reorder

    for lang in ("ar", "fa", "ur"):
        d = out / lang
        (d / "images").mkdir(parents=True, exist_ok=True)
        pack = packs / f"{lang}_web{which}"
        mm = np.memmap(pack / "clean.u8", dtype=np.uint8, mode="r")
        labels = []
        for line in (pack / "labels.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            png = d / "images" / (r["id"] + ".png")
            Image.fromarray(np.array(mm[r["off"]:r["off"] + r["h"] * r["w"]]).reshape(r["h"], r["w"]), mode="L").save(png)
            labels.append({"id": r["id"], "text": r["text"], "vis": reorder(r["text"], bool(r["rtl"])), "w": r["w"], "h": r["h"], "lang": lang,
                           "degr": "web", "vertical": False, "src": r["src"], "font": r["font"], "sha256": hashlib.sha256(png.read_bytes()).hexdigest()})
        (d / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels), encoding="utf-8")
        print(f"{lang}: {len(labels)} crops -> {d}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "materialize":  # materialize PACKS OUT dev|calib
        materialize(Path(a[1]), Path(a[2]), a[3])
    elif a and a[0] == "sheet":
        sheet(Path(a[1]), a[2], int(a[3]) if len(a) > 3 else 40)
    else:
        build(a[0], Path(a[1]), set(a[2:]))
