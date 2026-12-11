"""Line-level reading of the display dev crops: character error rate of PyTorch recognizers and of Tesseract (stock model, black box) on the same crops.

    uv run python -m eval.seg7_lines --model NAME=CKPT [--model ...] --lines DIR [--lines DIR ...] [--tesseract] [--json OUT]

DIR is a `<set>/lines` directory (images/*.png and labels.jsonl, as written by gen.seg7). CER is micro-averaged edit distance over the reference
characters, case-sensitive, with whitespace removed on both sides (a display has no word gaps). `--tesseract` adds the best of page modes 7 and
13 per line set (the lower pooled CER), on the crops padded with a white border.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image
from rapidfuzz.distance import Levenshtein

from eval.ms_lines import DevSet, hyps_of, load_model
from models.crnn import input_height


def squash(s: str) -> str:
    return "".join(s.split())


def cer(hyps: list[str], refs: list[str]) -> float:
    err = sum(Levenshtein.distance(squash(h), squash(r)) for h, r in zip(hyps, refs, strict=True))
    return 100.0 * err / max(1, sum(len(squash(r)) for r in refs))


def tess_hyps(root: Path, rows: list[dict], psm: int) -> list[str]:
    tess = os.path.expanduser("~/tools/tesseract/root/usr/bin/tesseract")
    libs = os.path.expanduser("~/tools/tesseract/root/usr/lib/x86_64-linux-gnu")
    env = dict(os.environ, OMP_THREAD_LIMIT="1", LD_LIBRARY_PATH=f"{libs}:{os.environ.get('LD_LIBRARY_PATH', '')}")
    out = []
    with tempfile.TemporaryDirectory() as td:
        for r in rows:
            with Image.open(root / "images" / (r["id"] + ".png")) as im:
                im = im.convert("L")
                pad = Image.new("L", (im.width + 40, im.height + 40), int(im.getpixel((0, 0))))
                pad.paste(im, (20, 20))
                pad.save(Path(td) / "c.png")
            p = subprocess.run([tess, "--tessdata-dir", os.path.expanduser("~/tools/tesseract/best"), str(Path(td) / "c.png"), "stdout", "-l", "eng", "--psm", str(psm)],
                               env=env, capture_output=True, text=True, timeout=120, check=False)
            out.append(p.stdout)
    return out


def upright_copy(root: Path, out: Path) -> Path:
    """A copy of a line set without the lines of turned panels (`turns_ccw` in the panel's truth file). The crops of a turned panel are cut in the turned
    frame and scaled to the input height there, so they cannot be turned back into a horizontal line; those panels are judged at page level, where
    the engine has to find the turn itself. Line ids are `<panel id>-l<k>`."""
    (out / "images").mkdir(parents=True)
    keep = []
    for ln in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln:
            continue
        r = json.loads(ln)
        tf = root.parent / "truth" / (r["id"].rsplit("-l", 1)[0] + ".json")
        if tf.exists() and int(json.loads(tf.read_text(encoding="utf-8")).get("turns_ccw", 0)) % 4:
            continue
        shutil.copy(root / "images" / (r["id"] + ".png"), out / "images" / (r["id"] + ".png"))
        keep.append(ln)
    (out / "labels.jsonl").write_text("\n".join(keep) + "\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--lines", action="append", required=True)
    ap.add_argument("--tesseract", action="store_true")
    ap.add_argument("--upright", action="store_true", help="leave out the lines of turned panels")
    ap.add_argument("--json")
    a = ap.parse_args()
    res: dict = {}
    models = []
    for spec in a.model:
        name, path = spec.split("=", 1)
        m, ck = load_model(path)
        models.append((name, m, ck["charset"]))
    allrefs: dict[str, tuple[list[str], list[str]]] = {}
    for d in a.lines:
        root = Path(d)
        setname = root.parent.name
        if a.upright:
            root = upright_copy(root, Path(tempfile.mkdtemp()) / "lines")
        rows = [json.loads(ln) for ln in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln]
        refs = [r["text"] for r in rows]
        res[setname] = {"lines": len(rows)}
        for name, m, charset in models:
            data = DevSet(root, charset, input_height(m.config))
            h = hyps_of(m, data, charset)
            res[setname][name] = round(cer(h, refs), 2)
            hh, rr = allrefs.setdefault(name, ([], []))
            hh += h
            rr += refs
        if a.tesseract:
            best = {psm: tess_hyps(root, rows, psm) for psm in (7, 13)}
            sc = {psm: cer(h, refs) for psm, h in best.items()}
            psm = min(sc, key=sc.get)
            res[setname]["tesseract"] = round(sc[psm], 2)
            res[setname]["tesseract_psm"] = psm
            hh, rr = allrefs.setdefault("tesseract", ([], []))
            hh += best[psm]
            rr += refs
    res["pooled"] = {k: round(cer(h, r), 2) for k, (h, r) in allrefs.items()}
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
