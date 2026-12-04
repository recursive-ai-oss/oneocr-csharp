"""Web-style text lines for the Indic recognizer: pages laid out by Chromium at screen sizes, one exact-truth crop per rendered line.

    uv run python -m gen.ms_web_lines CONFIG OUT [SET ...]       # configs/lines-ms-u170-web.yaml
    uv run python -m gen.ms_web_lines sheet OUT SET [N]          # contact sheet with the labels beside it (via gen.ms_lines.sheet)

Why: the recognizer's line packs are drawn by Pillow at one clean size. Browser text has its own rasterisation, hinting-free sub-pixel
placement at fractional device-pixel ratios and 11-20 px body sizes, and these web lines are where Telugu and Kannada lose words. This
generator renders Wikipedia paragraphs (training split articles only) in training-split fonts through the multi-script page renderer at a
random device-pixel ratio (1, 1.25, 1.5, 2, 3.125) and viewport width, and cuts each wrapped line the way the page reader does.

Truth: the label of a crop is the text of the DOM line it was cut from, read back from the browser's own grapheme-cluster rectangles
(pages/ms.py), with zero-width and bidi format characters removed. Nothing is read from an image. A line is kept only when every
character is in the charset and the crop has ink. Output is a clean pack (clean.u8 + labels.jsonl + RUN.json) as gen.ms_lines writes it,
so the GPU degradation stage and the trainer read it unchanged. Line `i` depends only on the config seed, the set name and `i`'s page.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from data import charset_ms
from gen import ms_lines, ms_text
from gen.ms_text import LANGS, Corpus
from pages import ms

HERE = Path(__file__).resolve().parents[1]
DPRS = [1.0, 1.0, 1.25, 1.5, 1.5, 2.0, 2.0, 3.125]
WIDTHS = [794, 1100, 1280]
PAGES_PER_COMBO = 20
_G: dict = {}


def combo_of(page: int, seed: int) -> tuple[float, int]:
    r = random.Random(f"{seed}/combo/{page // PAGES_PER_COMBO}")
    return r.choice(DPRS), r.choice(WIDTHS)


def init(cfg_path: str, set_name: str) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    spec = cfg["sets"][set_name]
    lang = LANGS[spec["lang"]]
    _G.update(cfg=cfg, spec=spec, lang=lang, name=set_name, book=ms_lines.FontBook(), corpus=Corpus(lang, spec["texts"]), renderer=None,
              combo=None, charset=set(charset_ms.load(HERE / "data" / f"charset-{lang.family}-v1.txt")[1:]))


def renderer_for(combo: tuple[float, int]) -> ms.Renderer:
    if _G["combo"] != combo:
        if _G["renderer"] is not None:
            _G["renderer"].__exit__()
        ms.DPR, ms.CSS_W = combo
        ms.CSS_H = 900
        r = ms.Renderer(Path(os.environ.get("TMPDIR", ".")) / f"msweb-{os.getpid()}")
        _G.update(renderer=r, combo=combo)
    return _G["renderer"]


def page_lines(page: int) -> list[dict]:
    cfg, spec, lang, corpus, book = _G["cfg"], _G["spec"], _G["lang"], _G["corpus"], _G["book"]
    seed = cfg["seed"]
    rng = random.Random(f"{seed}/{_G['name']}/{page}")
    combo = combo_of(page, seed)
    r = renderer_for(combo)
    plan = ms.plan_page(lang.code, "plain", spec["texts"], spec["fonts"], seed * 1000 + page, corpus, book)
    plan.size_pt = rng.uniform(8.5, 15.0)  # 11-20 CSS px, the body sizes of web pages
    plan.line_height = rng.uniform(1.4, 1.9)
    plan.params["margin_mm"] = round(rng.uniform(6, 60), 1)
    plan.params["justify"] = rng.random() < 0.2
    plan.params["ink"] = rng.choice([0, 0, 17, 34, 51])
    img, truth = r.render(plan)
    dpr = ms.DPR
    out = []
    all_lines = [ln for ln in truth["lines"] if ln["text"]]
    lines = [ln for ln in all_lines if len(ln["text"]) >= 2]
    rng.shuffle(lines)

    def crowded(ln: dict) -> bool:
        """Another line's box overlaps this one's rows and columns: its ink would be in the crop with no way to tell it from this line's."""
        x0, y0, x1, y1 = ln["box"]
        return any(o is not ln and o["box"][0] < x1 and o["box"][2] > x0 and min(y1, o["box"][3]) - max(y0, o["box"][1]) > 0.08 * (y1 - y0)
                   for o in all_lines)

    for ln in lines[: spec.get("lines_per_page", 24) * 3]:
        if len(out) >= spec.get("lines_per_page", 24):
            break
        text = ln["text"]
        if any(c not in _G["charset"] and c != " " for c in text) or crowded(ln):
            continue
        x0, y0, x1, y1 = ln["box"]
        h = y1 - y0
        if h < 8:
            continue
        # rows outside the line's own box are painted white (the page's background): they hold the neighbouring lines' ink
        gx0, gy0 = int(max(0, x0 - 0.5 * h)), int(max(0, y0 - 0.3 * h))
        reg = img.crop((gx0, gy0, int(min(img.width, x1 + 0.5 * h)), int(min(img.height, y1 + 0.3 * h))))
        a = np.asarray(reg).copy()
        a[: max(0, int(y0) - gy0)] = 255
        a[max(0, int(np.ceil(y1)) - gy0):] = 255
        arr = ms_lines.crop_and_scale(Image.fromarray(a), rng, em=h, ref=1.0)
        if arr is None or arr.shape[1] > 4000:
            continue
        out.append({"page": page, "text": text, "pix": arr, "font": truth["font"], "family": truth["font_family"], "dpr": dpr, "css_w": ms.CSS_W,
                    "size_pt": truth["font_size_pt"]})
    return out


def run_chunk(pages: list[int]) -> list[list[dict]]:
    res = []
    for p in pages:
        try:
            res.append(page_lines(p))
        except Exception as e:  # a page that does not fit or whose font failed is skipped; the page index is stable, so the set is reproducible
            print(f"page {p} skipped: {e}", file=sys.stderr, flush=True)
            res.append([])
    return res


def build(cfg_path: str, out: Path, only: set[str]) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    for name, spec in cfg["sets"].items():
        if only and name not in only:
            continue
        d = out / name
        if (d / "RUN.json").exists():
            print(name, "done already", flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        lang = LANGS[spec["lang"]]
        n_pages = int(spec["pages"])
        chunks = [list(range(s, min(s + PAGES_PER_COMBO, n_pages))) for s in range(0, n_pages, PAGES_PER_COMBO)]
        off, done = 0, 0
        with mp.get_context("fork").Pool(int(os.environ.get("MS_JOBS", "8")), initializer=init, initargs=(cfg_path, name)) as pool, \
                open(d / "clean.u8", "wb") as binf, open(d / "labels.jsonl", "w", encoding="utf-8") as lab:
            for res in pool.imap(run_chunk, chunks):
                for page in res:
                    for r in page:
                        pix = r.pop("pix")
                        raw = pix.tobytes()
                        binf.write(raw)
                        row = {"id": f"{name}-{done:07d}", "text": r["text"], "w": pix.shape[1], "h": ms_lines.HEIGHT, "off": off, "font": r["font"],
                               "sha256": hashlib.sha256(raw).hexdigest(), "lang": lang.code, "script": lang.script, "rtl": False, "vertical": False,
                               "family": r["family"], "src": "web", "fonts": spec["fonts"], "texts": spec["texts"], "page": r["page"],
                               "dpr": r["dpr"], "css_w": r["css_w"], "size_pt": r["size_pt"]}
                        lab.write(json.dumps(row, ensure_ascii=False) + "\n")
                        off += len(raw)
                        done += 1
        (d / "RUN.json").write_text(json.dumps({"config": os.path.basename(cfg_path), "seed": cfg["seed"], "set": name, "spec": spec, "lines": done,
                                                "pack_sha256": ms_lines.sha_file(d / "clean.u8"), "labels_sha256": ms_lines.sha_file(d / "labels.jsonl"),
                                                "chromium": "playwright chromium", "pillow": Image.__version__, "numpy": np.__version__},
                                               indent=1, ensure_ascii=False) + "\n")
        print(f"{name}: {done} lines from {n_pages} pages", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "sheet":
        ms_lines.sheet(Path(a[1]), a[2], int(a[3]) if len(a) > 3 else 40)
    else:
        build(a[0], Path(a[1]), set(a[2:]))
