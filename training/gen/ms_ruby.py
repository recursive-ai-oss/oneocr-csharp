"""Annotated CJK line generator: base text set with a pronunciation guide (ruby) in Chromium, truth is the base text only.

  uv run python -m gen.ms_ruby CONFIG OUT [SET ...]     # sets with `kind: ruby` -> OUT/<set>[-sNN]/{clean.u8, labels.jsonl, RUN.json}

Pages that carry a reading beside or above every ideograph exist in three forms: Japanese furigana, Chinese pinyin or bopomofo (zhuyin)
as HTML `<ruby>`, and fonts that draw the bopomofo themselves (those go through gen.ms_lines with `families:`). This generator covers the
HTML form, horizontal (annotation above the character) and vertical (annotation to the right of the column), with the browser's own ruby
layout, so the geometry is what a web page shows. The label is the base text: the annotation is ink the recognizer has to ignore.

The annotation text is drawn at random from the script's syllable inventory, not looked up: only what the ink looks like matters, and a
random reading can never leak into the label. Two crop modes mirror what a page reader can hand the recognizer: the whole ink band
including the annotation, or the base text's own band cut a little loose, which keeps slivers of the annotation at the edge.

Vertical columns are drawn top to bottom with the annotation on their right and then rotated 90 degrees counter-clockwise, the same
frame gen.ms_lines uses for vertical lines. Same pack format, crop convention and per-line seeding as gen.ms_lines
(Random(f"{seed}/{set}/{index}")).
"""

from __future__ import annotations

import hashlib
import io
import json
import multiprocessing as mp
import os
import random
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from data import charset_ms
from gen import ms_text
from gen.ms_lines import CLEAN_EM, HEIGHT, FontBook, crop_and_scale, font_root, sha_file
from gen.ms_text import LANGS, Corpus, label_of

HERE = Path(__file__).resolve().parents[1]
_G: dict = {}
LINES_PER_PAGE = 36

HIRAGANA = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんがぎぐげござじずぜぞだでどばびぶべぼぱぴぷぺぽ"
KATAKANA = "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワンガギグゲゴザジズゼゾダデドバビブベボ"
ZY_INITIAL = "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙ"
ZY_MEDIAL = "ㄧㄨㄩ"
ZY_FINAL = "ㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦ"
ZY_TONE = ["ˊ", "ˇ", "ˋ", "˙"]
PY_INITIAL = ["", "", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s", "y", "w"]
PY_FINAL = ["a", "ai", "an", "ang", "ao", "e", "ei", "en", "eng", "i", "ia", "ian", "iang", "iao", "ie", "in", "ing", "iu", "ong", "ou", "u", "ua", "uan",
            "uang", "ui", "un", "uo", "ü", "er"]
TONES = {"a": "āáǎà", "o": "ōóǒò", "e": "ēéěè", "i": "īíǐì", "u": "ūúǔù", "ü": "ǖǘǚǜ"}


def pinyin(rng: random.Random) -> str:
    s = rng.choice(PY_INITIAL) + rng.choice(PY_FINAL)
    tone = rng.randrange(5)  # 4 is the neutral tone: no mark
    if tone == 4:
        return s
    for v in ("a", "o", "e"):  # the mark goes on a, o or e, else on the later of i and u
        if v in s:
            i = s.index(v)
            return s[:i] + TONES[v][tone] + s[i + 1:]
    for i in range(len(s) - 1, -1, -1):
        if s[i] in "iuü":
            return s[:i] + TONES[s[i]][tone] + s[i + 1:]
    return s


def zhuyin(rng: random.Random) -> str:
    s = (rng.choice(ZY_INITIAL) if rng.random() < 0.75 else "") + (rng.choice(ZY_MEDIAL) if rng.random() < 0.4 else "") + rng.choice(ZY_FINAL)
    t = rng.randrange(5)  # first tone has no mark; the neutral mark is written before the syllable
    return "\u02d9" + s if t == 4 else s + ("", "\u02ca", "\u02c7", "\u02cb")[t]


def kana(rng: random.Random, n: int, katakana: bool) -> str:
    pool = KATAKANA if katakana else HIRAGANA
    return "".join(rng.choice(pool) for _ in range(n))


def is_han(c: str) -> bool:
    return unicodedata.name(c, "").startswith(("CJK UNIFIED", "CJK COMPATIBILITY IDEOGRAPH"))


def annotate(rng: random.Random, text: str, scheme: str, share: float) -> tuple[str, str]:
    """HTML of `text` with ruby over a `share` of its ideographs, and the annotation characters used (to pick a font that covers them)."""
    out, used, i = [], [], 0
    esc = {"&": "&amp;", "<": "&lt;", ">": "&gt;"}

    def b(s: str) -> str:
        return '<span class="b">' + "".join(esc.get(c, c) for c in s) + "</span>"

    while i < len(text):
        c = text[i]
        if not is_han(c):
            j = i
            while j < len(text) and not is_han(text[j]):
                j += 1
            out.append(b(text[i:j]))
            i = j
            continue
        j = i
        while j < len(text) and is_han(text[j]):
            j += 1
        run = text[i:j]
        if scheme == "kana":  # furigana: a reading over a whole word, or over each character
            k = 0
            while k < len(run):
                n = rng.choice([1, 1, 2, 2, 3]) if rng.random() < 0.5 else 1
                part = run[k:k + n]
                k += n
                if rng.random() < share:
                    rt = kana(rng, rng.choice([1, 2, 2, 3, 3, 4]) if len(part) == 1 else rng.choice([2, 3, 4, 5, 6]), rng.random() < 0.08)
                    out.append(f"<ruby>{b(part)}<rt>{rt}</rt></ruby>")
                    used.append(rt)
                else:
                    out.append(b(part))
        else:  # Chinese: one syllable over every character
            for ch in run:
                if rng.random() < share:
                    rt = pinyin(rng) if scheme == "pinyin" else zhuyin(rng)
                    out.append(f"<ruby>{b(ch)}<rt>{rt}</rt></ruby>")
                    used.append(rt)
                else:
                    out.append(b(ch))
        i = j
    return "".join(out), "".join(used)


def init(cfg_path: str, set_name: str) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    spec = cfg["sets"][set_name]
    lang = LANGS[spec["lang"]]
    book = FontBook()
    _G.update(cfg=cfg, spec=spec, lang=lang, name=set_name, book=book, corpus=Corpus(lang, spec["texts"]),
              cands=book.candidates(lang.group, spec["fonts"]), pw=None, browser=None)
    _G["charset"] = set(charset_ms.load(HERE / "data" / f"charset-{lang.family}-v1.txt")[1:])
    _G["tmp"] = Path(tempfile.mkdtemp(prefix="ruby-", dir=os.environ.get("TMPDIR")))


def plan_line(idx: int) -> dict | None:
    cfg, spec, corpus, book = _G["cfg"], _G["spec"], _G["corpus"], _G["book"]
    rng = random.Random(f"{cfg['seed']}/{_G['name']}/{idx}")
    schemes = spec["schemes"]
    for _attempt in range(40):
        vertical = rng.random() < spec.get("vertical", 0.0)
        mix = cfg["mixes"][spec["mix"]]
        if vertical:
            mix = {k: v for k, v in mix.items() if k in ("book", "numbers", "uniform", "short")}
        drawn, kind = ms_text.sample_line(rng, corpus, mix)
        if vertical:
            drawn = ms_text.to_digits(drawn, "fullwidth", 0.5, rng) if rng.random() < 0.6 else ms_text.to_digits(drawn, "han", 0.5, rng)
        label = label_of(drawn)
        if not label or any(c not in _G["charset"] for c in label) or len(label) > spec.get("max_chars", 40):
            continue
        if not any(is_han(c) for c in label):
            continue
        scheme = rng.choices(list(schemes), weights=list(schemes.values()))[0]
        share = 1.0 if rng.random() < 0.5 else rng.uniform(0.25, 1.0)
        html, rts = annotate(rng, drawn, scheme, share)
        cps = {ord(c) for c in drawn} - {0x20}
        fonts = [f for f in _G["cands"] if cps - {ord(c) for c in ms_text.FORMAT_CHARS} <= book.coverage(f["file"])]
        if not fonts:
            continue
        f = rng.choice(fonts)
        rcps = {ord(c) for c in rts}
        if rcps <= book.coverage(f["file"]) and rng.random() < 0.6:
            rf = f
        else:
            rfs = [g for g in _G["cands"] if rcps <= book.coverage(g["file"]) and g["file"].count("Bold") == 0]
            if not rfs:
                continue
            rf = rng.choice(rfs)
        return {"idx": idx, "label": label, "drawn": drawn if drawn != label else None, "html": html, "font": f, "rfont": rf, "vertical": vertical,
                "kind": kind, "scheme": scheme, "share": round(share, 3), "rt": rng.uniform(0.38, 0.55), "gray": rng.choice([0, 0, 0, 40, 80]),
                "mode": "band" if rng.random() < 0.3 else "ink", "seed": rng.random()}
    return None


def css_font(name: str, rel: str) -> str:
    return f"@font-face{{font-family:'{name}';src:url('file://{font_root() / rel}')}}"


PAGE_JS = """() => [...document.querySelectorAll('.l')].map(d => {
  const r = d.getBoundingClientRect(), u = [1e9, 1e9, -1e9, -1e9];
  for (const b of d.querySelectorAll('.b')) { const q = b.getBoundingClientRect(); u[0] = Math.min(u[0], q.left); u[1] = Math.min(u[1], q.top); u[2] = Math.max(u[2], q.right); u[3] = Math.max(u[3], q.bottom); }
  return {box: [r.left + scrollX, r.top + scrollY, r.right + scrollX, r.bottom + scrollY], base: [u[0] + scrollX, u[1] + scrollY, u[2] + scrollX, u[3] + scrollY]};
})"""


def render_group(plans: list[dict]) -> list[tuple[dict, Image.Image, list[float]]]:
    """One page of lines set in the same base font, cut back into one image per line."""
    if _G["browser"] is None:
        from playwright.sync_api import sync_playwright

        _G["pw"] = sync_playwright().start()
        _G["browser"] = _G["pw"].chromium.launch()
    fonts = {p["rfont"]["file"] for p in plans} | {plans[0]["font"]["file"]}
    faces = "".join(css_font(f"f{k}", rel) for k, rel in enumerate(sorted(fonts)))
    fid = {rel: f"f{k}" for k, rel in enumerate(sorted(fonts))}
    divs = []
    for p in plans:
        wm = "vertical-rl;text-orientation:mixed" if p["vertical"] else "horizontal-tb"
        col = f"rgb({p['gray']},{p['gray']},{p['gray']})"
        rt = f"<rt style=\"font-family:'{fid[p['rfont']['file']]}';font-size:{p['rt']:.3f}em\">"
        body = p["html"].replace("<rt>", rt)
        divs.append(f"<div class=\"l\" lang=\"{_G['lang'].tag}\" style=\"font-family:'{fid[p['font']['file']]}';writing-mode:{wm};color:{col}\">{body}</div>")
    html = (f"<!doctype html><meta charset=utf-8><style>{faces}html,body{{margin:0;background:#fff}}"
            f"#c{{display:flex;flex-wrap:wrap;gap:24px;align-items:flex-start;width:2600px}}"
            f".l{{font-size:{CLEAN_EM}px;line-height:1.25;white-space:nowrap;padding:{round(1.9 * CLEAN_EM)}px;width:max-content;background:#fff}}"
            f"</style><div id=c>{''.join(divs)}</div>")
    path = _G["tmp"] / "page.html"
    path.write_text(html, encoding="utf-8")
    page = _G["browser"].new_page(viewport={"width": 2600, "height": 1000}, device_scale_factor=1)
    try:
        page.goto(f"file://{path}")
        page.evaluate("document.fonts.ready")
        geo = page.evaluate(PAGE_JS)
        shot = Image.open(io.BytesIO(page.screenshot(full_page=True))).convert("L")
    finally:
        page.close()
    out = []
    for p, g in zip(plans, geo, strict=True):
        x0, y0, x1, y1 = (int(round(v)) for v in g["box"])
        bx0, by0, bx1, by1 = g["base"]
        img = shot.crop((x0, y0, x1, y1))
        if p["mode"] == "band":  # the base text's own band, a little loose: annotation ink survives only at its edge
            m = 0.12 * CLEAN_EM
            if p["vertical"]:
                img = img.crop((max(0, int(bx0 - x0 - m)), 0, min(img.width, int(bx1 - x0 + m)), img.height))
            else:
                img = img.crop((0, max(0, int(by0 - y0 - m)), img.width, min(img.height, int(by1 - y0 + m))))
        if p["vertical"]:
            img = img.rotate(90, expand=True, fillcolor=255)
        out.append((p, img, g["base"]))
    return out


def run_chunk(idxs: list[int]) -> list[dict | None]:
    plans = [plan_line(i) for i in idxs]
    res: dict[int, dict | None] = {i: None for i in idxs}
    groups: dict[tuple, list[dict]] = {}
    for p in plans:
        if p:
            groups.setdefault((p["font"]["file"], p["vertical"]), []).append(p)
    for (_font, _v), ps in sorted(groups.items()):
        for s in range(0, len(ps), LINES_PER_PAGE):
            try:
                rendered = render_group(ps[s:s + LINES_PER_PAGE])
            except Exception as exc:  # noqa: BLE001 - a font the browser rejects costs its lines, not the run
                print("page failed:", type(exc).__name__, str(exc)[:120], file=sys.stderr, flush=True)
                continue
            for p, img, _base in rendered:
                rng = random.Random(f"{_G['cfg']['seed']}/{_G['name']}/{p['idx']}/crop")
                arr = crop_and_scale(img, rng, CLEAN_EM, rng.uniform(0.92, 1.12))
                if arr is None or arr.shape[1] > 4000:
                    continue
                res[p["idx"]] = {"idx": p["idx"], "text": p["label"], "drawn": p["drawn"], "pix": arr, "font": p["font"]["file"],
                                 "family": p["font"]["family"], "vertical": p["vertical"], "kind": p["kind"], "annot": p["scheme"],
                                 "share": p["share"], "crop": p["mode"], "rt_font": p["rfont"]["file"]}
    return [res[i] for i in idxs]


def build(cfg_path: str, out: Path, only: set[str]) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    shard = int(cfg.get("shard", 20000))
    for name, spec in cfg["sets"].items():
        if spec.get("kind") != "ruby" or (only and name not in only):
            continue
        n_all = int(os.environ.get("MS_N", spec["n"]))
        for k, lo in enumerate(range(0, n_all, shard) if n_all > shard else [0]):
            hi = min(lo + shard, n_all)
            pack = f"{name}-s{k:02d}" if n_all > shard else name
            if (out / pack / "RUN.json").exists():
                print(pack, "done already", flush=True)
                continue
            build_pack(cfg, cfg_path, name, pack, spec, range(lo, hi), out)


def build_pack(cfg: dict, cfg_path: str, name: str, pack: str, spec: dict, rows: range, out: Path) -> None:
    lang = LANGS[spec["lang"]]
    d = out / pack
    d.mkdir(parents=True, exist_ok=True)
    step = 600
    chunks = [list(range(s, min(s + step, rows.stop))) for s in range(rows.start, rows.stop, step)]
    with mp.get_context("fork").Pool(int(os.environ.get("MS_JOBS", "8")), initializer=init, initargs=(cfg_path, name)) as pool, \
            open(d / "clean.u8", "wb") as binf, open(d / "labels.jsonl", "w", encoding="utf-8") as lab:
        off, done, skipped = 0, 0, 0
        for res in pool.imap(run_chunk, chunks):
            for r in res:
                if r is None:
                    skipped += 1
                    continue
                pix = r.pop("pix")
                raw = pix.tobytes()
                binf.write(raw)
                row = {"id": f"{name}-{r['idx']:07d}", "text": r["text"], "w": pix.shape[1], "h": HEIGHT, "off": off, "font": r["font"],
                       "sha256": hashlib.sha256(raw).hexdigest(), "lang": lang.code, "script": lang.script, "rtl": False, "vertical": r["vertical"],
                       "family": r["family"], "src": r["kind"], "fonts": spec["fonts"], "texts": spec["texts"], "annot": r["annot"],
                       "annot_share": r["share"], "crop": r["crop"], "rt_font": r["rt_font"]}
                if r["drawn"]:
                    row["drawn"] = r["drawn"]
                lab.write(json.dumps(row, ensure_ascii=False) + "\n")
                off += len(raw)
                done += 1
    from PIL import __version__ as pil

    (d / "RUN.json").write_text(json.dumps({"config": os.path.basename(cfg_path), "seed": cfg["seed"], "set": name, "pack": pack, "first_index": rows.start,
                                            "spec": spec, "lines": done, "skipped": skipped, "pack_sha256": sha_file(d / "clean.u8"),
                                            "labels_sha256": sha_file(d / "labels.jsonl"), "pillow": pil, "numpy": np.__version__},
                                           indent=1, ensure_ascii=False) + "\n")
    print(f"{pack}: {done} lines, {skipped} skipped", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    build(a[0], Path(a[1]), set(a[2:]))
