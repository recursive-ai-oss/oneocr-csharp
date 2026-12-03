"""Tesseract (stock `tessdata_best` models, run as a black box) on the dev line crops, and the line-level table against our recognizers.

    uv run python -m eval.ms_tess_lines run --dev DIR --family cjk --out DIR [--n 600] [--jobs 16]
    uv run python -m eval.ms_tess_lines table --dev DIR --family cjk --tess DIR --checkpoint best.pt [--n 600] [--out table.md]

Both read the same degraded crops (eval.ms_lines materialize), so the engines see identical pixels. Every line is read with the
language's model at page-segmentation modes 7 and 13, at 1x and 3x (bicubic, 10 px white border), plus `<lang>+eng` on mixed lines; vertical
lines (ja, zh-Hant), which our crops carry rotated a quarter turn counter-clockwise, are also turned back upright and read with the `_vert`
model (modes 5 and 7). The table takes, per language and kind, the combination with the lowest character error: the hardest baseline.
Text is compared after NFC, whitespace collapse, and (for Han and kana) dropping whitespace beside such characters, which Tesseract
inserts between ideographs; the same normalisation is applied to ours.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from rapidfuzz.distance import Levenshtein

from data.families_ms import FAMILIES

LANG_MODEL = {"zh-Hans": "chi_sim", "zh-Hant": "chi_tra", "ja": "jpn", "ko": "kor", "ar": "ara", "fa": "fas", "ur": "urd", "he": "heb",
              "hi": "hin", "bn": "ben", "ta": "tam", "te": "tel", "gu": "guj", "pa": "pan", "kn": "kan", "ml": "mal", "or": "ori"}
VERT_MODEL = {"ja": "jpn_vert", "zh-Hant": "chi_tra_vert", "zh-Hans": "chi_sim_vert"}
TESS = os.path.expanduser("~/tools/tesseract/root/usr/bin/tesseract")
LIBS = os.path.expanduser("~/tools/tesseract/root/usr/lib/x86_64-linux-gnu")
TESSDATA = os.path.expanduser("~/tools/tesseract/best-ms")
CJK = "\u2e80-\u9fff\u3040-\u30ff\uf900-\ufaff\uff00-\uffef\u3000-\u303f"
_SPACE_BY_CJK = re.compile(rf"\s*([{CJK}])\s*")


def norm(text: str, cjk: bool) -> str:
    t = unicodedata.normalize("NFC", text).replace("\x0c", " ")
    t = " ".join(t.split())
    return _SPACE_BY_CJK.sub(r"\1", t) if cjk else t


def kind_of(r: dict) -> str:
    if r["vertical"]:
        return "vertical"
    if r["src"] == "mixed":
        return "mixed"
    return "scan" if r["degr"] == "heldout" else "clean"


def subset(rows: list[dict], n: int) -> list[dict]:
    """About n lines in blocks of two consecutive ones out of every 8n/... : dev lines alternate light and heavy degradation, so a plain stride
    would keep only one of the two (the first line of every block of 2 is light, the second heavy)."""
    if not n or n >= len(rows):
        return rows
    block = max(2, 2 * (len(rows) // n))
    return [r for i, r in enumerate(rows) if i % block < 2][:n]


def combos(lang: str, r: dict) -> list[tuple[str, int, int, bool]]:
    """(model, psm, scale, upright vertical) the line is read with."""
    m = LANG_MODEL[lang]
    out = [(m, p, s, False) for p in (7, 13) for s in (1, 3)]
    if r["src"] == "mixed":
        out += [(f"{m}+eng", p, s, False) for p in (7, 13) for s in (1, 3)]
    if r["vertical"] and lang in VERT_MODEL:
        out += [(VERT_MODEL[lang], p, s, True) for p in (5, 7) for s in (1, 3)]
    return out


def read(img: Path, model: str, psm: int, scale: int, upright: bool, tmp: Path) -> str:
    with Image.open(img) as im:
        im = im.convert("L")
        if upright:
            im = im.rotate(-90, expand=True)  # a crop is the column turned 90 degrees counter-clockwise; turn it back
        if scale != 1:
            im = im.resize((im.width * scale, im.height * scale), Image.BICUBIC)
        canvas = Image.new("L", (im.width + 20, im.height + 20), 255)
        canvas.paste(im, (10, 10))
        f = tempfile.NamedTemporaryFile(dir=tmp, suffix=".png", delete=False)
        canvas.save(f.name)
    env = dict(os.environ, OMP_THREAD_LIMIT="1", LD_LIBRARY_PATH=f"{LIBS}:{os.environ.get('LD_LIBRARY_PATH', '')}")
    try:
        p = subprocess.run([TESS, "--tessdata-dir", TESSDATA, f.name, "stdout", "-l", model, "--psm", str(psm)], env=env,
                           capture_output=True, timeout=120, check=False)
        return p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return ""
    finally:
        os.unlink(f.name)


def run(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR", str(out))))
    for lang in FAMILIES[a.family]["langs"]:
        dest = out / f"{lang}.json"
        root = Path(a.dev) / lang
        done = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
        rows = [r for r in subset([json.loads(ln) for ln in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln], a.n)
                if r["id"] not in done]
        jobs = [(r, c) for r in rows for c in combos(lang, r)]
        with ThreadPoolExecutor(a.jobs) as ex:
            texts = list(ex.map(lambda j, root=root: read(root / "images" / (j[0]["id"] + ".png"), *j[1], tmp), jobs))
        res: dict[str, dict] = dict(done)
        for (r, c), t in zip(jobs, texts, strict=True):
            res.setdefault(r["id"], {})[f"{c[0]}-psm{c[1]}-x{c[2]}{'-upright' if c[3] else ''}"] = t
        dest.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        print(lang, len(rows), "lines", len(jobs), "reads", flush=True)


def cer(h: str, ref: str) -> tuple[int, int]:
    return Levenshtein.distance(h, ref), len(ref)


def table(a) -> None:
    import torch  # noqa: F401 - the model side needs it

    from data.visual_order import reorder
    from eval.ms_lines import DevSet, hyps_of, load_model
    from models.crnn import input_height

    model, ck = load_model(a.checkpoint)
    fam = FAMILIES[a.family]
    rows_out = ["| language | kind | lines | ours CER % | Tesseract best CER % | best mode | ours WER % | Tesseract WER % | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for lang in fam["langs"]:
        root = Path(a.dev) / lang
        sel = subset([json.loads(ln) for ln in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln], a.n)
        ids = {r["id"] for r in sel}
        data = DevSet(root, ck["charset"], input_height(model.config))
        hyps = hyps_of(model, data, ck["charset"])
        tess = json.loads((Path(a.tess) / f"{lang}.json").read_text(encoding="utf-8"))
        cjk = lang in ("zh-Hans", "zh-Hant", "ja")
        spaced = not cjk
        agg: dict[str, dict] = {}
        for i, r in enumerate(data.rows):
            if r["id"] not in ids:
                continue
            ref = norm(data.logical[i], cjk)
            ours = norm(reorder(hyps[i]) if fam["rtl"] else hyps[i], cjk)
            for k in ("all", kind_of(r)):
                g = agg.setdefault(k, {"lines": 0, "ours": [0, 0], "ow": [0, 0], "modes": {}})
                g["lines"] += 1
                e, n = cer(ours, ref)
                g["ours"][0] += e
                g["ours"][1] += n
                if spaced:
                    g["ow"][0] += Levenshtein.distance(ours.split(), ref.split())
                    g["ow"][1] += len(ref.split())
                for mode, t in tess.get(r["id"], {}).items():
                    h = norm(t, cjk)
                    m = g["modes"].setdefault(mode, {"c": [0, 0], "w": [0, 0], "n": 0})
                    m["c"][0] += Levenshtein.distance(h, ref)
                    m["c"][1] += len(ref)
                    m["n"] += 1
                    if spaced:
                        m["w"][0] += Levenshtein.distance(h.split(), ref.split())
                        m["w"][1] += len(ref.split())
        for k, g in agg.items():
            full = [(m, v) for m, v in g["modes"].items() if v["n"] == g["lines"]] or list(g["modes"].items())  # a mode that read every line of the kind
            best_mode, best = min(full, key=lambda mv: mv[1]["c"][0] / max(1, mv[1]["c"][1]))
            oc = g["ours"][0] / max(1, g["ours"][1])
            tc = best["c"][0] / max(1, best["c"][1])
            ow = g["ow"][0] / g["ow"][1] if g["ow"][1] else None
            bw = min((v["w"][0] / v["w"][1] for _, v in full if v["w"][1]), default=None)
            f = lambda v: "-" if v is None else f"{100 * v:.2f}"  # noqa: E731
            verdict = "win" if oc <= tc else "LOSS"
            rows_out.append(f"| {lang} | {k} | {g['lines']} | {f(oc)} | {f(tc)} | {best_mode} | {f(ow)} | {f(bw)} | {verdict} |")
            summary[f"{lang}/{k}"] = {"ours_cer": oc, "tess_cer": tc, "tess_mode": best_mode, "ours_wer": ow, "tess_wer": bw}
    text = "\n".join(rows_out)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
        Path(a.out).with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dev", required=True)
    r.add_argument("--family", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=600)
    r.add_argument("--jobs", type=int, default=8)
    r.set_defaults(f=run)
    t = sub.add_parser("table")
    t.add_argument("--dev", required=True)
    t.add_argument("--family", required=True)
    t.add_argument("--tess", required=True)
    t.add_argument("--checkpoint", required=True)
    t.add_argument("--n", type=int, default=600)
    t.add_argument("--out")
    t.set_defaults(f=table)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
