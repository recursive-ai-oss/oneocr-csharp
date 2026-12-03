"""Latin-family line packs for the script identifier: Latin, Greek and Cyrillic prose, numbers and short labels, in the clean-pack format.

  ONEOCR_FONT_ROOT=... ONEOCR_TEXT_ROOT=... uv run python -m gen.id_latin OUT [--n-train N]

The identifier has to tell the family recognizers' scripts from the Latin recognizer's, and the multi-script packs hold no Latin-only lines
(their Latin runs sit inside other scripts). These lines come from the Latin pipeline's own sources: the pinned Google Fonts families of
data/fonts.yaml (open licences) and the public-domain books of data/texts.yaml. Sets: `latn_train` (training fonts and books),
`latn_calib` and `latn_dev` (held-out fonts and books; the held-out books are split between the two by position). A line's label is the text
that was drawn; everything is seeded by the line's index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml
from fontTools.ttLib import TTFont
from PIL import Image, ImageFont

from data import texts
from gen.ms_lines import HEIGHT, crop_and_scale, render_line, sha_file

HERE = Path(__file__).resolve().parents[1]
EM = 64.0
SEED = 20262159


class _Lang:
    tag = "en"
    rtl = False


def font_files(split: str) -> list[dict]:
    fonts = yaml.safe_load((HERE / "data" / "fonts.yaml").read_text(encoding="utf-8"))["fonts"]
    return [f for f in fonts if f["split"] == split]


def sample_text(rng: random.Random, books: list, kind: str) -> str:
    langs = sorted(books)
    lang = rng.choice(langs)
    _bid, paras = rng.choice(books[lang])
    words = rng.choice(paras)
    if kind == "numbers":
        n = rng.randint(1, 4)
        return " ".join(rng.choice(["%d" % rng.randint(0, 99999), "%d.%02d" % (rng.randint(0, 9999), rng.randint(0, 99)),
                                    "%02d/%02d/%d" % (rng.randint(1, 28), rng.randint(1, 12), rng.randint(1950, 2030)),
                                    "$%s" % f"{rng.randint(1, 99999):,}", "%d%%" % rng.randint(1, 100)]) for _ in range(n))
    n_chars = rng.choice([8, 14, 22, 30, 40, 55]) if kind == "book" else rng.randint(2, 12)
    i = rng.randrange(max(1, len(words) - 2))
    out: list[str] = []
    while i < len(words) and len(" ".join(out + [words[i]])) <= n_chars:
        out.append(words[i])
        i += 1
    return " ".join(out) or words[0][:n_chars]


def build_set(out: Path, name: str, n: int, fonts_split: str, books_split: str, part: str | None) -> None:
    root = Path(os.environ["ONEOCR_FONT_ROOT"])
    fonts = font_files(fonts_split)
    allbooks = texts.load_books(books_split)
    if part:  # held-out books are shared by dev and calibration: alternate books
        want = 0 if part == "dev" else 1
        allbooks = {lg: [b for k, b in enumerate(v) if k % 2 == want] for lg, v in allbooks.items()}
        allbooks = {lg: v for lg, v in allbooks.items() if v}
    cov: dict[str, frozenset[int]] = {}

    def coverage(rel: str) -> frozenset[int]:
        if rel not in cov:
            t = TTFont(root / rel, lazy=True)
            cov[rel] = frozenset(t.getBestCmap())
            t.close()
        return cov[rel]

    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    off, done = 0, 0
    with open(d / "clean.u8", "wb") as binf, open(d / "labels.jsonl", "w", encoding="utf-8") as lab:
        idx = 0
        while done < n:
            rng = random.Random(f"{SEED}/{name}/{idx}")
            idx += 1
            kind = rng.choices(["book", "numbers", "short"], [0.7, 0.15, 0.15])[0]
            text = sample_text(rng, allbooks, kind)
            cps = {ord(c) for c in text} - {0x20}
            ok = [f for f in fonts if cps <= coverage(f["file"])]
            if not ok:
                continue
            f = rng.choice(ok)
            try:
                font = ImageFont.truetype(str(root / f["file"]), size=round(EM), layout_engine=ImageFont.Layout.RAQM)
                img = render_line(text, font, _Lang, False, EM)
            except OSError:
                continue
            arr = crop_and_scale(img, rng, EM, rng.uniform(0.92, 1.12))
            if arr is None or arr.shape[1] > 4000:
                continue
            raw = arr.tobytes()
            binf.write(raw)
            lab.write(json.dumps({"id": f"{name}-{done:07d}", "text": text, "w": arr.shape[1], "h": HEIGHT, "off": off, "font": f["file"],
                                  "sha256": hashlib.sha256(raw).hexdigest(), "lang": "latn", "script": "Latn", "rtl": False, "vertical": False,
                                  "family": f["family"], "src": kind, "fonts": fonts_split, "texts": books_split}, ensure_ascii=False) + "\n")
            off += len(raw)
            done += 1
    (d / "RUN.json").write_text(json.dumps({"set": name, "seed": SEED, "lines": done, "pack_sha256": sha_file(d / "clean.u8"),
                                            "labels_sha256": sha_file(d / "labels.jsonl"), "pillow": Image.__version__, "numpy": np.__version__},
                                           indent=1) + "\n")
    print(name, done, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n-train", type=int, default=60000)
    a = ap.parse_args()
    out = Path(a.out)
    build_set(out, "latn_train", a.n_train, "train", "train", None)
    build_set(out, "latn_calib", 3000, "heldout", "heldout", "calib")
    build_set(out, "latn_dev", 2000, "heldout", "heldout", "dev")


if __name__ == "__main__":
    main()
