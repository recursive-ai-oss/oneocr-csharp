"""Cuts the multi-script evaluation sets (dev and sealed) from the page generator.

    python -m oneocr_bench.ms_sets cut --name ms-dev-v1 --split dev --seeds ms-dev-seeds.json --out DIR [--sets ms-ar-clean ...] [--count 30]
    python -m oneocr_bench.ms_sets overlap DIR_A DIR_B            # prints how many text lines and font families two cuts share (hashes only)
    python -m oneocr_bench.ms_sets lock DIR                        # SHA256SUMS over every file, then read-only

Run it from `training/` (it imports the page generator from there): `PYTHONPATH=../bench uv run python -m oneocr_bench.ms_sets ...`.

Sets are named `ms-<lang>-<category>`; per language (zh-Hans -> zhhans, zh-Hant -> zhhant):
  clean     synthetic pages at 300 dpi: prose, two columns, tables, forms
  scan      the same recipes, then the 1.0 scan degradation (skew, 150/200 dpi, faint ink, blur, noise, JPEG)
  mixed     prose and tables with Latin words, figures and acronyms inside (right-to-left lines with left-to-right runs)
  vertical  columns read right to left (ja, zh-Hant only)
Mixed-script tune pages (not part of any cut unless named with --sets; used to pick routing constants, never as a gate): per language in
BILINGUAL, `ms-<lang>-bilingual` (the language's page with an English title and abstract under it), `-bilingualrev` (an English page with a
block of the language), and the same two degraded as scans (`-bilingualscan`, `-bilingualrevscan`). English text is from the held-out
public-domain books; blocks of English are marked `latin` in the truth.
A page is drawn in a font of the cut's own split (dev or sealed), from articles of the same split; the two splits share neither fonts nor
articles (a script with no sealed font reuses its dev font and says so in the manifest). Truth is the browser's own geometry; geometric
degradation moves every box with the pixels (`quad`), and `ink` boxes come from the clean render's pixels as in the Latin sets.
Pages are reproducible from (seeds file, set, index).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import stat
import sys
from pathlib import Path

import numpy as np
from PIL import Image

TRAINING = Path(os.environ.get("ONEOCR_TRAINING", Path(__file__).resolve().parents[2] / "training"))
sys.path.insert(0, str(TRAINING))

from gen.ms_lines import FontBook
from gen.ms_text import LANGS, Corpus
from pages import ms

from .degrade import degrade_scan

CATEGORIES = ("clean", "scan", "mixed")
BILINGUAL = ("zh-Hans", "zh-Hant", "ja", "ko", "ar", "he", "hi")
BILINGUAL_CATEGORIES = ("bilingual", "bilingualrev", "bilingualscan", "bilingualrevscan")
_LATIN: list[str] = []


def latin_paragraphs() -> list[str]:
    """English prose paragraphs of the held-out books (loaded once)."""
    if not _LATIN:
        from data import texts

        for _, paras in texts.load_books("heldout")["en"]:
            _LATIN.extend(" ".join(p) for p in paras)
    return _LATIN
VERTICAL = ("ja", "zh-Hant")
LAYOUT_CYCLE = ["plain", "plain", "two_col", "table", "plain", "form", "two_col", "table"]


def key(lang: str) -> str:
    return lang.lower().replace("-", "")


def set_names(bilingual: bool = False) -> dict[str, tuple[str, str]]:
    out = {}
    if bilingual:
        for lang in BILINGUAL:
            for cat in BILINGUAL_CATEGORIES:
                out[f"ms-{key(lang)}-{cat}"] = (lang, cat)
    for lang in LANGS:
        for cat in CATEGORIES:
            out[f"ms-{key(lang)}-{cat}"] = (lang, cat)
        if lang in VERTICAL:
            out[f"ms-{key(lang)}-vertical"] = (lang, "vertical")
    return out


def root_sets(root) -> dict[str, tuple[str, str]]:
    """The sets of a cut as (language, category): from its manifest when it has one (real-page cuts add their own rows), else the generated names."""
    mf = Path(root) / "manifest.json"
    if mf.exists():
        sets = json.loads(mf.read_text()).get("sets")
        if sets:
            return {n: (m["lang"], m["category"]) for n, m in sets.items()}
    return set_names()


INK_REL, INK_MIN = 0.3, 12


def add_ink(words: list[dict], img: Image.Image) -> None:
    """`ink` = extent of the word's ink in the clean render (same rule as the Latin sets: 30 % of the peak contrast)."""
    a = np.asarray(img.convert("L"), np.int16)
    h, w = a.shape
    for t in words:
        x0, y0, x1, y1 = t["box"]
        px0, py0, px1, py1 = max(0, math.floor(x0) - 1), max(0, math.floor(y0)), min(w, math.ceil(x1) + 1), min(h, math.ceil(y1))
        reg = a[py0:py1, px0:px1]
        if reg.size == 0:
            t["ink"] = list(t["box"])
            continue
        bg = np.bincount((reg // 4).ravel()).argmax() * 4 + 2
        d = np.abs(reg - bg)
        peak = int(d.max())
        if peak < INK_MIN:
            t["ink"] = list(t["box"])
            continue
        m = d >= max(8.0, INK_REL * peak)
        cols, rows = np.flatnonzero(m.any(axis=0)), np.flatnonzero(m.any(axis=1))
        t["ink"] = [float(px0 + cols[0]), float(py0 + rows[0]), float(px0 + cols[-1] + 1), float(py0 + rows[-1] + 1)]


def flatten(truth: dict) -> dict:
    """Blocks refer to flat line indexes; lines refer to flat word indexes (so one geometry transform moves everything)."""
    lines, words, blocks = [], [], []
    for b in truth["blocks"]:
        idxs = []
        for ln in b["lines"]:
            if not ln["text"]:
                continue
            li = len(lines)
            widx = []
            for w in ln["words"]:
                widx.append(len(words))
                words.append({"text": w["text"], "box": w["box"], "block": b["index"], "line": li})
            lines.append({"text": ln["text"], "box": ln["box"], "block": b["index"], "direction": b["direction"], "vertical": b["vertical"], "words": widx})
            idxs.append(li)
        blocks.append({"index": b["index"], "kind": b["kind"], "direction": b["direction"], "vertical": b["vertical"], "lines": idxs,
                       **({"latin": True} if b.get("latin") else {})})
    t = {k: v for k, v in truth.items() if k not in ("blocks", "lines", "words")}
    t.update(blocks=blocks, lines=lines, words=words)
    return t


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def page_seed(base: int, name: str, i: int, attempt: int) -> int:
    return int(sha(f"{base}/{name}/{i}/{attempt}".encode())[:12], 16)


def cut_set(name: str, lang: str, cat: str, count: int, base: int, split: str, out: Path, r: ms.Renderer, corpus_cache: dict, book: FontBook,
            font_split: str | None = None) -> dict:
    L = LANGS[lang]
    if lang not in corpus_cache:
        corpus_cache[lang] = Corpus(L, split)
    corpus = corpus_cache[lang]
    fonts_split = font_split or split
    if not book.candidates(L.group, split):
        # no font reserved for this cut: a calibration cut draws from the training fonts (dev fonts stay evaluation-only), the others reuse
        # the dev font; the manifest says which
        fonts_split = "train" if split == "calib" else "dev"
    entries, line_hashes = [], []
    for i in range(count):
        layout = {"vertical": "vertical", "mixed": "mixed", "bilingual": "bilingual", "bilingualscan": "bilingual", "bilingualrev": "bilingual_rev",
                  "bilingualrevscan": "bilingual_rev"}.get(cat) or LAYOUT_CYCLE[i % len(LAYOUT_CYCLE)]
        if cat == "mixed" and i % 4 == 3:
            layout = "table"
        page_fonts, font_missing = fonts_split, 0
        for attempt in range(12):
            seed = page_seed(base, name, i, attempt)
            if font_missing >= 3:
                page_fonts = "dev"  # the sealed font of some scripts lacks glyphs the sealed texts use (Gujarati): that page takes the dev font
            if attempt >= 6 and layout in ("table", "form", "two_col"):
                layout = "plain"  # a layout that keeps failing for this text is replaced by plain prose
            try:
                spec = ms.plan_page(lang, layout, split, page_fonts, seed, corpus, book, latin_paragraphs() if layout.startswith("bilingual") else None)
                img, truth = r.render(spec)
            except RuntimeError as exc:
                font_missing += "font for" in str(exc)
                continue
            if len(truth["words"]) < 20:
                continue
            if cat.startswith("bilingual") and not (any(b.get("latin") for b in truth["blocks"]) and any(not b.get("latin") for b in truth["blocks"])):
                continue  # the page was cut short and lost one of its two languages
            break
        else:
            raise RuntimeError(f"{name} page {i}: no page could be drawn")
        t = flatten(truth)
        add_ink(t["words"], img)
        pid = f"{name.split('-', 1)[1]}-{i:03d}"
        t.update(id=pid, set=name, category=cat, seed=seed, font_split=page_fonts, text_split=split)
        if cat.endswith("scan"):
            rng = random.Random(seed)
            nrng = np.random.default_rng(seed)
            items = t["lines"] + t["words"]
            data, moved, params = degrade_scan(img, items, rng, nrng)
            t["lines"], t["words"] = moved[:len(t["lines"])], moved[len(t["lines"]):]
            t["degradation"] = params
            ext, payload = "jpg", data
        else:
            buf = io.BytesIO()
            img.save(buf, "PNG", compress_level=6)
            ext, payload = "png", buf.getvalue()
        (out / "pages").mkdir(parents=True, exist_ok=True)
        (out / "truth").mkdir(parents=True, exist_ok=True)
        tb = (json.dumps(t, ensure_ascii=False, indent=1) + "\n").encode()
        (out / "pages" / f"{pid}.{ext}").write_bytes(payload)
        (out / "truth" / f"{pid}.json").write_bytes(tb)
        (out / "truth" / f"{pid}.txt").write_text(t["text"], encoding="utf-8")
        for ln in t["lines"]:
            line_hashes.append(sha(ln["text"].encode()))
        entries.append({"id": pid, "layout": layout, "font": t["font"], "font_split": page_fonts, "lines": len(t["lines"]), "words": len(t["words"]),
                        "image_sha256": sha(payload), "truth_sha256": sha(tb)})
    return {"set": name, "lang": lang, "script": L.script, "category": cat, "count": count, "font_split": fonts_split,
            "pages_with_dev_font": sum(1 for e in entries if e["font_split"] != fonts_split), "pages": entries,
            "line_sha256": sorted(set(line_hashes))}


def cut(a) -> None:
    # `--seeds env:NAME` reads the base seed from an environment variable (the sealed cut keeps its seed out of every file in the repo)
    base = int(os.environ[a.seeds[4:]]) if a.seeds.startswith("env:") else int(json.loads(Path(a.seeds).read_text())["seed"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = set_names(bilingual=True)
    todo = [n for n in names if (n in a.sets if a.sets else not names[n][1].startswith("bilingual"))]
    book = FontBook()
    cache: dict = {}
    manifest = {"name": a.name, "split": a.split, "sets": {}}
    with ms.Renderer(out / ".tmp") as r:
        manifest["chromium"] = r.version()
        for n in todo:
            if (out / n / "manifest.json").exists():
                print(n, "done already", flush=True)  # a cut that was interrupted resumes at the next unfinished set
                continue
            lang, cat = names[n]
            m = cut_set(n, lang, cat, a.count, base, a.split, out / n, r, cache, book, a.font_split)
            (out / n / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n")
            manifest["sets"][n] = {k: m[k] for k in ("lang", "script", "category", "count", "font_split")}
            print(n, len(m["pages"]), flush=True)
    import PIL

    manifest.update(pillow=PIL.__version__, numpy=np.__version__)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")


def overlap(a) -> None:
    def load(d: Path):
        lines, fams = set(), set()
        for mf in d.glob("*/manifest.json"):
            m = json.loads(mf.read_text())
            lines |= set(m["line_sha256"])
            fams |= {p["font"].split("/")[1] for p in m["pages"]}
        return lines, fams

    la, fa = load(Path(a.dir_a))
    lb, fb = load(Path(a.dir_b))
    print(json.dumps({"lines_a": len(la), "lines_b": len(lb), "shared_lines": len(la & lb), "font_families_a": len(fa), "font_families_b": len(fb),
                      "shared_font_families": len(fa & fb)}))


def merge(a) -> None:
    """Moves the sets of several partial cuts (run side by side) into one directory and writes its manifest."""
    root = Path(a.dir)
    top: dict = {}
    for part in sorted(root.glob("part*")):
        pm = json.loads((part / "manifest.json").read_text())
        top.setdefault("name", pm["name"])
        top.setdefault("split", pm["split"])
        for k in ("chromium", "pillow", "numpy"):
            top.setdefault(k, pm.get(k))
        top.setdefault("sets", {})
        for d in sorted(part.glob("ms-*")):
            m = json.loads((d / "manifest.json").read_text())
            top["sets"][d.name] = {k: m[k] for k in ("lang", "script", "category", "count", "font_split", "pages_with_dev_font") if k in m}
            d.rename(root / d.name)
        for p in [part / "manifest.json", part / ".tmp"]:
            if p.is_dir():
                import shutil

                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
        part.rmdir()
    top["sets"] = dict(sorted(top["sets"].items()))
    (root / "manifest.json").write_text(json.dumps(top, ensure_ascii=False, indent=1) + "\n")
    print(len(top["sets"]), "sets")


def lock(a) -> None:
    root = Path(a.dir)
    sums = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS" and ".tmp" not in p.parts:
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}")
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print("SHA256SUMS", hashlib.sha256(("\n".join(sums) + "\n").encode()).hexdigest(), len(sums), "files")
    for p in [root, *root.rglob("*")]:
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cut")
    c.add_argument("--name", required=True)
    c.add_argument("--split", choices=["dev", "sealed", "calib"], required=True)
    c.add_argument("--seeds", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--sets", nargs="*")
    c.add_argument("--count", type=int, default=30)
    c.add_argument("--font-split", choices=["dev", "sealed", "calib", "train"], help="draw fonts from this split while the texts come from --split (a calibration cut that looks like the dev pages)")
    c.set_defaults(f=cut)
    o = sub.add_parser("overlap")
    o.add_argument("dir_a")
    o.add_argument("dir_b")
    o.set_defaults(f=overlap)
    g = sub.add_parser("merge")
    g.add_argument("dir")
    g.set_defaults(f=merge)
    k = sub.add_parser("lock")
    k.add_argument("dir")
    k.set_defaults(f=lock)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
