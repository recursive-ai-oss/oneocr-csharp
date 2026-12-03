"""Tesseract (stock `tessdata_best` models, black box) over the multi-script sets, scored with the multi-script scorer.

    python -m oneocr_bench.ms_tess run --root DEV_DIR --out RESULTS_DIR [--sets ms-ar-clean ...] [--jobs 16]
    python -m oneocr_bench.ms_tess report --root DEV_DIR --out RESULTS_DIR [--json TABLE.json]

For every set the language's model is tried with page-segmentation modes 3, 4, 6 and 11 (vertical sets: the `_vert` model with modes 5, 3,
6 and the horizontal model with 3), and `<lang>+eng` as well on the mixed sets; every page is its own single-thread process
(OMP_THREAD_LIMIT=1). A (model, mode) pair that already has its directory is not run again, so an interrupted run resumes. As on the
Latin sets the best mode is chosen per category and per metric, the hardest baseline for a per-metric gate: `report` prints the best value
of each metric with its mode next to the mode with the lowest CER.

Each hypothesis directory holds `<id>.txt` (Tesseract's text output) and `<id>.json` (`words` and `lines` with boxes and confidences from
its TSV output, confidence scaled to 0-1) so detection and calibration can be scored.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .ms_score import score_dir
from .ms_sets import root_sets

LANG_MODEL = {"zh-Hans": "chi_sim", "zh-Hant": "chi_tra", "ja": "jpn", "ko": "kor", "ar": "ara", "fa": "fas", "ur": "urd", "he": "heb", "hi": "hin",
              "bn": "ben", "ta": "tam", "te": "tel", "gu": "guj", "pa": "pan", "kn": "kan", "ml": "mal", "or": "ori"}
VERT_MODEL = {"ja": "jpn_vert", "zh-Hant": "chi_tra_vert"}
TESS = os.path.expanduser("~/tools/tesseract/root/usr/bin/tesseract")
LIBS = os.path.expanduser("~/tools/tesseract/root/usr/lib/x86_64-linux-gnu")
TESSDATA = os.path.expanduser("~/tools/tesseract/best-ms")


def combos(lang: str, cat: str) -> list[tuple[str, int]]:
    m = LANG_MODEL[lang]
    if cat == "vertical":
        return [(VERT_MODEL[lang], 5), (VERT_MODEL[lang], 3), (VERT_MODEL[lang], 6), (m, 3)]
    out = [(m, p) for p in (3, 4, 6, 11)]
    if cat in ("mixed", "pdf", "web"):  # real pages carry Latin words too
        out += [(f"{m}+eng", p) for p in (3, 6)]
    return out


def run_page(img: Path, model: str, psm: int, out_base: Path) -> None:
    if out_base.with_suffix(".json").exists():  # the sidecar is written last: a page that has it is complete, so a cut-off run resumes by page
        return
    env = dict(os.environ, OMP_THREAD_LIMIT="1", LD_LIBRARY_PATH=f"{LIBS}:{os.environ.get('LD_LIBRARY_PATH', '')}")
    subprocess.run([TESS, "--tessdata-dir", TESSDATA, str(img), str(out_base), "-l", model, "--psm", str(psm), "-c", "tessedit_create_txt=1",
                    "-c", "tessedit_create_tsv=1"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=600)
    tsv = out_base.with_suffix(".tsv")
    words, lines = [], {}
    if tsv.exists():
        with open(tsv, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if r["level"] == "5" and (r["text"] or "").strip():
                    x, y, w, h = (int(r[k]) for k in ("left", "top", "width", "height"))
                    c = max(float(r["conf"]), 0.0) / 100.0
                    words.append({"text": r["text"], "box": [x, y, x + w, y + h], "confidence": c})
                    k = (r["block_num"], r["par_num"], r["line_num"])
                    ln = lines.setdefault(k, {"text": [], "box": [x, y, x + w, y + h], "c": []})
                    ln["text"].append(r["text"])
                    ln["c"].append(c)
                    ln["box"] = [min(ln["box"][0], x), min(ln["box"][1], y), max(ln["box"][2], x + w), max(ln["box"][3], y + h)]
        tsv.unlink()
    side = {"words": words, "lines": [{"text": " ".join(v["text"]), "box": v["box"], "confidence": sum(v["c"]) / len(v["c"])} for v in lines.values()]}
    out_base.with_suffix(".json").write_text(json.dumps(side, ensure_ascii=False) + "\n", encoding="utf-8")
    if not out_base.with_suffix(".txt").exists():
        out_base.with_suffix(".txt").write_text("", encoding="utf-8")


def run(a) -> None:
    names = root_sets(a.root)
    todo = [n for n in names if (not a.sets or n in a.sets) and (Path(a.root) / n / "pages").exists()]
    t0 = time.time()
    for n in todo:
        lang, cat = names[n]
        pages = sorted((Path(a.root) / n / "pages").iterdir())
        for model, psm in combos(lang, cat):
            d = Path(a.out) / n / f"{model}-psm{psm}"
            if (d / "DONE").exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(a.jobs) as ex:
                list(ex.map(lambda p: run_page(p, model, psm, d / p.stem), pages))
            (d / "DONE").write_text(f"{len(pages)}\n")
            print(f"{n} {model} psm{psm} {time.time() - t0:.0f}s", flush=True)


def report(a) -> None:
    names = root_sets(a.root)
    rows = ["| set | best-CER mode | CER % | WER % | order % | best CER % (mode) | best WER % (mode) | best order % (mode) | pages |", "|---|---|---|---|---|---|---|---|---|"]
    table = {}
    for n, (lang, cat) in names.items():
        d = Path(a.out) / n
        if not d.exists():
            continue
        res = {}
        for sub in sorted(d.iterdir()):
            if (sub / "DONE").exists():
                res[sub.name] = score_dir(Path(a.root) / n / "truth", sub, lang)
        if not res:
            continue
        best = min(res, key=lambda k: res[k]["cer"])
        pick = lambda key: min((k for k in res if res[k][key] is not None), key=lambda k: res[k][key], default=None)  # noqa: E731
        bw, bo = pick("wer"), pick("order")
        f = lambda v: "-" if v is None else f"{100 * v:.2f}"  # noqa: E731
        rows.append(f"| {n} | {best} | {f(res[best]['cer'])} | {f(res[best]['wer'])} | {f(res[best]['order'])} | {f(res[best]['cer'])} ({best}) | "
                    f"{f(res[bw]['wer']) if bw else '-'} ({bw or '-'}) | {f(res[bo]['order'])} ({bo}) | {res[best]['pages']} |")
        table[n] = {"best_cer": best, "modes": res}
    print("\n".join(rows))
    if a.json:
        Path(a.json).write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, f in (("run", run), ("report", report)):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--sets", nargs="*")
        p.add_argument("--jobs", type=int, default=8)
        p.add_argument("--json")
        p.set_defaults(f=f)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
