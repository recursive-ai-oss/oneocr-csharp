"""Multi-script line generator: clean packs for the GPU degradation stage, exact truth in logical order.

  uv run python -m gen.ms_lines CONFIG OUT [SET ...]       # render the sets of a config into OUT/<set>[-sNN]/{clean.u8, labels.jsonl, RUN.json}
  uv run python -m gen.ms_lines sheet OUT SET [N]           # contact sheet (OUT/<set>/sheet.png and sheet.txt with the labels)
  uv run python -m gen.ms_lines stats OUT FAMILY SET...     # class coverage of the packs of the named sets against a family's charset

The output format is the Latin pipeline's clean pack (black text on white, height 48, rows concatenated in clean.u8, one JSON per line in
labels.jsonl) plus language, script, font, direction and seed fields, so degrade.materialize and train.data.PackSet read it unchanged.

Shaping: Pillow with Raqm, which is HarfBuzz for shaping (Arabic joining, Indic conjuncts and reordering, kana and vertical alternates) and
FriBiDi for the Unicode bidirectional algorithm (UAX #9). Right-to-left lines are drawn as the algorithm lays them out; the label is the
logical-order string. The recognizer's crop is the rendered picture, so what it sees is a visual-order line and the label is logical order:
the recognizer output (visual left to right) has to be turned into logical order with UAX #9 by the page stage.

Crop convention (same as the Latin line generator, so training sees what the page reader cuts): ink box height H (raised to 0.85 x a
reference height for lines without tall glyphs), cut H/4 above and below and H/2 left and right with jitter, scaled to height 48.
Vertical lines (ja, zh-Hant) are drawn top to bottom in one column with the font's vertical alternates and then rotated 90 degrees
counter-clockwise, so the first character is at the left and the line reads like a horizontal one; the label is the text in reading order.

Per-line randomness comes from Random(f"{seed}/{set}/{index}"), so a line depends on nothing but its index and the config.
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
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from data import charset_ms
from gen import ms_text
from gen.ms_text import LANGS, Corpus, label_of

HERE = Path(__file__).resolve().parents[1]
CLEAN_EM = 28
HEIGHT = 48
_G: dict = {}


def font_root() -> Path:
    return Path(os.environ.get("ONEOCR_FONT_ROOT", "fonts-cache"))


class FontBook:
    """Font files of the multi-script manifest grouped by script group and split, with their code point coverage."""

    def __init__(self, only: list[str] | None = None):
        spec = yaml.safe_load((HERE / "data" / "font_families_ms.yaml").read_text(encoding="utf-8"))
        manifest = yaml.safe_load((HERE / "data" / "fonts_ms.yaml").read_text(encoding="utf-8"))["fonts"]
        self.groups = spec["scripts"]
        # families that draw ink the label does not contain (annotation fonts) stay out of every ordinary set; a set that names its `families`
        # (the annotated-text sets) draws from exactly those, annotation fonts included
        excluded = set(spec.get("excluded") or []) if only is None else set()
        self.files: dict[str, list[dict]] = {}
        for f in manifest:
            if "Italic" in f["file"] or f["family"] in excluded or (only is not None and f["family"] not in only):
                continue
            self.files.setdefault(f["family"], []).append(f)
        self._cov: dict[str, frozenset[int]] = {}

    def coverage(self, rel: str) -> frozenset[int]:
        if rel not in self._cov:
            font = TTFont(font_root() / rel, lazy=True)
            self._cov[rel] = frozenset(font.getBestCmap())
            font.close()
        return self._cov[rel]

    def candidates(self, group: str, split: str) -> list[dict]:
        return [f for fam, fs in self.files.items() if group in self.groups.get(fam, []) for f in fs if f["split"] == split]


def load_font(rel: str, size: float, rng: random.Random) -> tuple[ImageFont.FreeTypeFont, dict]:
    font = ImageFont.truetype(str(font_root() / rel), size=round(size), layout_engine=ImageFont.Layout.RAQM)
    info: dict = {}
    try:
        axes = font.get_variation_axes()
    except OSError:
        axes = []
    if axes:
        vals, names = [], {}
        for a in axes:
            name = a["name"].decode() if isinstance(a["name"], bytes) else a["name"]
            v = a["default"]
            if name.lower() in ("weight", "wght"):
                lo, hi = max(a["minimum"], 300), min(a["maximum"], 800)
                v = rng.choice([w for w in (300, 400, 400, 400, 500, 600, 700) if lo <= w <= hi] or [a["default"]])
            vals.append(v)
            names[name] = v
        font.set_variation_by_axes(vals)
        info["axes"] = names
    return font, info


def render_line(text: str, font: ImageFont.FreeTypeFont, lang, vertical: bool, em: float) -> Image.Image | None:
    """Black text on white, generous margins."""
    kw = {"language": lang.tag}
    if vertical:
        kw.update(direction="ttb", features=["vert", "vrt2", "kern"])
        length = font.getlength(text, **kw)
        w, h = int(em * 3.2), int(length + 3.2 * em)
        img = Image.new("L", (w, h), 255)
        ImageDraw.Draw(img).text((w / 2, 1.6 * em), text, font=font, fill=0, anchor="mt", **kw)
        return img.rotate(90, expand=True, fillcolor=255)
    length = font.getlength(text, **kw)
    w, h = int(length + 3.6 * em) + 2, int(3.0 * em)
    img = Image.new("L", (w, h), 255)
    ImageDraw.Draw(img).text((1.8 * em, 1.5 * em), text, font=font, fill=0, anchor="lm", **kw)
    return img


def crop_and_scale(img: Image.Image, rng: random.Random, em: float, ref: float) -> np.ndarray | None:
    a = np.asarray(img, np.uint8)
    ink = a < 0.6 * 255
    if not ink.any():
        return None
    cols, rows = np.flatnonzero(ink.any(0)), np.flatnonzero(ink.any(1))
    ix0, ix1, iy0, iy1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
    hh = max(iy1 - iy0, 0.85 * ref * em)
    vm = [rng.uniform(0.18, 0.32) for _ in range(2)]
    hm = [rng.uniform(0.35, 0.65) for _ in range(2)]
    cy = (iy0 + iy1) / 2
    x0, x1 = max(0, int(ix0 - hm[0] * hh)), min(a.shape[1], int(np.ceil(ix1 + hm[1] * hh)))
    y0, y1 = max(0, int(cy - hh / 2 - vm[0] * hh)), min(a.shape[0], int(np.ceil(cy + hh / 2 + vm[1] * hh)))
    crop = Image.fromarray(a[y0:y1, x0:x1])
    w = max(1, int(crop.width * HEIGHT / crop.height + 0.5))
    return np.asarray(crop.resize((w, HEIGHT), Image.Resampling.LANCZOS), np.uint8)


def init(cfg_path: str, set_name: str):
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    spec = cfg["sets"][set_name]
    lang = LANGS[spec["lang"]]
    book = FontBook(spec.get("families"))
    _G.update(cfg=cfg, spec=spec, lang=lang, name=set_name, book=book, corpus=Corpus(lang, spec["texts"]),
              cands=book.candidates(lang.group, spec["fonts"]))
    if not _G["cands"]:
        raise RuntimeError(f"no {spec['fonts']} fonts for {lang.group}")
    _G["charset"] = set(charset_ms.load(HERE / "data" / f"charset-{lang.family}-v1.txt")[1:])


def make_line(idx: int) -> dict | None:
    cfg, spec, lang, corpus, book = _G["cfg"], _G["spec"], _G["lang"], _G["corpus"], _G["book"]
    rng = random.Random(f"{cfg['seed']}/{_G['name']}/{idx}")
    for _attempt in range(40):
        vertical = lang.vertical_p > 0 and rng.random() < spec.get("vertical", lang.vertical_p)
        mix = cfg["mixes"][spec["mix"]] if isinstance(spec["mix"], str) else spec["mix"]
        if vertical:  # no Latin runs inside vertical columns
            mix = {k: v for k, v in mix.items() if k in ("book", "numbers", "uniform", "short")}
        drawn, kind = ms_text.sample_line(rng, corpus, mix)
        if vertical:
            drawn = ms_text.to_digits(drawn, "fullwidth", 0.5, rng) if rng.random() < 0.6 else ms_text.to_digits(drawn, "han", 0.5, rng)
        label = label_of(drawn)
        if not label or any(c not in _G["charset"] for c in label):
            continue
        if len(label) > spec.get("max_chars", 60):
            continue
        cps = {ord(c) for c in drawn} - {0x20}
        fonts = [f for f in _G["cands"] if cps - ms_text_zw() <= book.coverage(f["file"])]
        if not fonts:
            continue
        f = rng.choice(fonts)
        font, info = load_font(f["file"], CLEAN_EM, rng)
        try:
            img = render_line(drawn, font, lang, vertical, CLEAN_EM)
        except OSError:  # the shaper gave up on this string in this font
            continue
        arr = crop_and_scale(img, rng, CLEAN_EM, rng.uniform(0.92, 1.12))
        if arr is None or arr.shape[1] > 4000:
            continue
        return {"idx": idx, "text": label, "drawn": drawn if drawn != label else None, "pix": arr, "font": f["file"], "family": f["family"],
                "vertical": vertical, "kind": kind, "variation": info.get("axes")}
    return None


def ms_text_zw() -> set[int]:
    return {ord(c) for c in ms_text.FORMAT_CHARS}


def run_chunk(idxs: list[int]) -> list[dict | None]:
    return [make_line(i) for i in idxs]


def build(cfg_path: str, out: Path, only: set[str]) -> None:
    """A set of more than `shard` lines (default 20,000) is written as packs `<set>-s00`, `<set>-s01`, ...: a pack that has its RUN.json is finished,
    so an interrupted run resumes at the next shard. Line `idx` is the same line whatever the sharding (its randomness depends on the set name
    and idx only)."""
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    shard = int(cfg.get("shard", 20000))
    for name, spec in cfg["sets"].items():
        if (only and name not in only) or spec.get("kind") == "ruby":  # ruby sets are rendered by gen.ms_ruby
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
    chunks = [list(range(s, min(s + 200, rows.stop))) for s in range(rows.start, rows.stop, 200)]
    with mp.get_context("fork").Pool(int(os.environ.get("MS_JOBS", "8")), initializer=init, initargs=(cfg_path, name)) as pool, \
            open(d / "clean.u8", "wb") as binf, open(d / "labels.jsonl", "w", encoding="utf-8") as lab:
        off, done, skipped = 0, 0, 0
        for res in pool.imap(run_chunk, chunks):  # ordered, so the pack is the same whatever the worker count
            for r in res:
                if r is None:
                    skipped += 1
                    continue
                pix = r.pop("pix")
                raw = pix.tobytes()
                binf.write(raw)
                row = {"id": f"{name}-{r['idx']:07d}", "text": r["text"], "w": pix.shape[1], "h": HEIGHT, "off": off, "font": r["font"],
                       "sha256": hashlib.sha256(raw).hexdigest(), "lang": lang.code, "script": lang.script, "rtl": lang.rtl,
                       "vertical": r["vertical"], "family": r["family"], "src": r["kind"], "fonts": spec["fonts"], "texts": spec["texts"]}
                if r["drawn"]:
                    row["drawn"] = r["drawn"]
                if r["variation"]:
                    row["variation"] = r["variation"]
                lab.write(json.dumps(row, ensure_ascii=False) + "\n")
                off += len(raw)
                done += 1
    (d / "RUN.json").write_text(json.dumps({"config": os.path.basename(cfg_path), "seed": cfg["seed"], "set": name, "pack": pack, "first_index": rows.start,
                                            "spec": spec, "lines": done,
                                            "skipped": skipped, "pack_sha256": sha_file(d / "clean.u8"), "labels_sha256": sha_file(d / "labels.jsonl"),
                                            "pillow": Image.__version__, "numpy": np.__version__}, indent=1, ensure_ascii=False) + "\n")
    print(f"{pack}: {done} lines, {skipped} skipped", flush=True)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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
    (d / "sheet.txt").write_text("\n".join(f"{i}\t{r['family']}\t{'V' if r['vertical'] else ''}\t{r['text']}" for i, r in enumerate(rows)) + "\n", encoding="utf-8")


def stats(out: Path, prefix: str) -> dict:
    """Lines, characters, fonts and class frequencies over the packs of the sets whose name starts with `prefix` (e.g. `zhhans_train`)."""
    from collections import Counter

    chars: Counter = Counter()
    fonts: set[str] = set()
    lines, widths, vertical = 0, 0, 0
    for d in sorted(out.glob(f"{prefix}*")):
        if not (d / "RUN.json").exists():
            continue
        for line in (d / "labels.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            chars.update(r["text"])
            fonts.add(r["family"])
            lines += 1
            widths += r["w"]
            vertical += bool(r["vertical"])
    return {"set": prefix, "lines": lines, "chars": sum(chars.values()), "mean_chars": round(sum(chars.values()) / max(lines, 1), 2),
            "mean_width": round(widths / max(lines, 1)), "vertical": vertical, "font_families": len(fonts), "classes_seen": len(chars), "counts": chars}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "stats":  # stats OUT FAMILY SET_PREFIX...: class coverage of the training sets of a family
        from collections import Counter

        total: Counter = Counter()
        for pre in a[3:]:
            s = stats(Path(a[1]), pre)
            total.update(s.pop("counts"))
            print(json.dumps(s, ensure_ascii=False))
        cs = charset_ms.load(HERE / "data" / f"charset-{a[2]}-v1.txt")[1:]
        freq = [total.get(c, 0) for c in cs]
        print(json.dumps({"family": a[2], "classes": len(cs), "unseen": sum(f == 0 for f in freq), "under_10": sum(f < 10 for f in freq),
                          "under_50": sum(f < 50 for f in freq), "under_200": sum(f < 200 for f in freq), "chars": sum(freq)}))
    elif a and a[0] == "sheet":
        sheet(Path(a[1]), a[2], int(a[3]) if len(a) > 3 else 40)
    else:
        build(a[0], Path(a[1]), set(a[2:]))
