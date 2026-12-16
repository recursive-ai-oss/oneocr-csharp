#!/usr/bin/env python3
"""Reads the lines a display refiner found with the display recognizer, and scores values exact and line CER.

    python -m eval.display_pool_read --pool POOL --dump DUMP.json --recognizer CKPT [--margin-x 0.5 --margin-y 0.25] --out OUT.json
        [--reporter DIR --reporter-finder CKPT@LONG --reporter-refiner NAME=CKPT ...]

DUMP is written by `eval.display_pool_oof --dump`: per photograph the finder's windows, the truth boxes and each refiner's lines. A truth
line with text is *exact* when a found line matches its box (IoU >= 0.5, one to one) and the recognizer reads it as the truth text (white
space removed; a display has no word gaps). Line CER is the edit distance over the truth characters, a truth line nobody found counting as
an empty reading. `truth boxes` is the recognizer on the truth boxes themselves: the ceiling of reading when detection is perfect, so the
difference to a refiner's row is what detection costs and the row itself is what reading costs.

Each box is cut with a margin of `--margin-x` / `--margin-y` times its height on the left and right / top and bottom, then scaled to the
recognizer's input height. The page reader cuts the ink box with a quarter of the line height above and below and half of it on each side;
the refiner's boxes are looser than ink, so this is an approximation of the engine's crop, not the engine's crop.

Only three sources of the pool carry truth text (the evaluation photographs of the real display set), so values and CER are over those.
The reporter photographs have values only: a value counts when some found line is read as exactly that text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein

from eval.ms_lines import greedy, load_model
from models.crnn import input_height
from train.data import to_input


def squash(s: str) -> str:
    return "".join(s.split())


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def match(truth: list, pred: list, thr: float = 0.5) -> dict[int, int]:
    """Greedy one-to-one matching by IoU: truth index -> prediction index."""
    pairs = sorted(((iou(t, p), i, j) for i, t in enumerate(truth) for j, p in enumerate(pred)), reverse=True)
    out: dict[int, int] = {}
    used: set[int] = set()
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in out and j not in used:
            out[i] = j
            used.add(j)
    return out


class Reader:
    def __init__(self, ckpt: str, mx: float, my: float, device: str = "cuda"):
        self.model, ck = load_model(ckpt, device)
        self.charset = ck["charset"]
        self.h = input_height(self.model.config)
        self.mx, self.my, self.device = mx, my, device

    @torch.no_grad()
    def read(self, img: Image.Image, boxes: list) -> list[str]:
        out = []
        for b in boxes:
            hh = max(1.0, b[3] - b[1])
            box = (
                int(max(0, b[0] - self.mx * hh)), int(max(0, b[1] - self.my * hh)),
                int(min(img.width, b[2] + self.mx * hh)), int(min(img.height, b[3] + self.my * hh)),
            )  # fmt: skip
            if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                out.append("")
                continue
            crop = img.crop(box).resize((max(8, round((box[2] - box[0]) * self.h / (box[3] - box[1]))), self.h), Image.BICUBIC)
            x = torch.from_numpy(np.asarray(crop, dtype=np.uint8).copy())[None, None]
            lg = self.model(to_input(x, self.device), torch.tensor([crop.width])).float().cpu()[0, : self.model.out_len(crop.width)]
            out.append(greedy(lg, self.charset))
        return out


class Tally:
    def __init__(self):
        self.lines = self.found = self.exact = self.empty = self.err = self.chars = self.exact_found = 0

    def add(self, truth_text: str, found: bool, read: str) -> None:
        t, r = squash(truth_text), squash(read) if found else ""
        self.lines += 1
        self.found += found
        self.chars += len(t)
        self.err += Levenshtein.distance(r, t)
        if found:
            self.exact_found += r == t
            self.empty += r == ""
        self.exact += found and r == t

    def row(self) -> dict:
        n = max(1, self.lines)
        return {
            "lines": self.lines, "found_pct": round(100 * self.found / n, 1), "exact_pct": round(100 * self.exact / n, 1),
            "exact_of_found_pct": round(100 * self.exact_found / max(1, self.found), 1),
            "empty_reads_of_found_pct": round(100 * self.empty / max(1, self.found), 1),
            "line_cer_pct": round(100 * self.err / max(1, self.chars), 1),
        }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--recognizer", required=True, help="recognizer checkpoint (.pt)")
    ap.add_argument("--margin-x", type=float, default=0.5)
    ap.add_argument("--margin-y", type=float, default=0.25)
    ap.add_argument("--reporter", help="directory with img/photoN.jpg and truth/photoN.txt (values only)")
    ap.add_argument("--reporter-finder", help="CKPT@LONG, a window finder that never saw the reporter photographs")
    ap.add_argument("--reporter-refiner", action="append", default=[], help="NAME=CKPT")
    ap.add_argument("--thr", type=float, default=0.5, help="finder layout threshold for the reporter photographs")
    ap.add_argument("--expand", type=float, default=0.6, help="refiner box growth for the reporter photographs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = Path(a.pool)
    rd = Reader(a.recognizer, a.margin_x, a.margin_y)
    dump = json.loads(Path(a.dump).read_text())
    tallies: dict = {}
    errors: dict = {}  # what a wrong reading is: decimal point only, other characters dropped/added, or substituted
    for pid, d in dump.items():
        t = json.loads((pool / "truth" / f"{pid}.json").read_text())
        texts = [ln.get("text") for ln in t["lines"]]
        if not any(texts):
            continue
        img = Image.open(pool / "pages" / t["image"]).convert("L")
        truth = d["truth"]
        variants = {"truth boxes": {i: i for i in range(len(truth))}}
        reads = {"truth boxes": rd.read(img, truth)}
        for name, lines in d["lines"].items():
            variants[name] = match(truth, lines)
            reads[name] = rd.read(img, lines)
        for vname, mt in variants.items():
            for i, text in enumerate(texts):
                if not text:
                    continue
                j = mt.get(i)
                found = j is not None
                for key in ("ALL", f"source:{d['source']}", f"pool:{pid.split('__')[0]}"):
                    tallies.setdefault((vname, key), Tally()).add(text, found, reads[vname][j] if found else "")
                if found and squash(reads[vname][j]) != squash(text):
                    r, t = squash(reads[vname][j]), squash(text)
                    kind = (
                        "point" if r.replace(".", "") == t.replace(".", "") else
                        "length" if len(r) != len(t) else "substitution"
                    )  # fmt: skip
                    errors.setdefault(vname, {}).setdefault(kind, 0)
                    errors[vname][kind] += 1
    res = {f"{v}|{k}": t.row() for (v, k), t in sorted(tallies.items())}
    res["_wrong_readings"] = errors
    if a.reporter and a.reporter_finder:
        from eval import display_pool_oof
        from eval.det_refiner import crop_box
        from eval.display_pool_oof import MARGIN, load_refiner, read_lines
        from eval.display_windows import Proposer

        display_pool_oof.EXPAND = a.expand

        finder = Proposer("rep=" + a.reporter_finder, "cuda")
        refiners = {n: load_refiner(p) for n, p in (s.split("=", 1) for s in a.reporter_refiner)}
        rep = Path(a.reporter)
        tot = dict.fromkeys(refiners, 0)
        values = 0
        detail = {}
        for tf in sorted((rep / "truth").glob("*.txt")):
            want = [squash(v) for v in tf.read_text().split() if v]
            img = Image.open(next(iter((rep / "img").glob(tf.stem + ".*")))).convert("L")
            wins = finder.propose(img, a.thr, {})
            values += len(want)
            for n, (model, dev) in refiners.items():
                preds = [read_lines(model, img, crop_box(b, img.size, MARGIN), dev) for b in wins]
                lines = np.concatenate(preds).tolist() if preds else []
                got = {squash(s) for s in rd.read(img, lines)}
                hit = [v for v in want if v in got]
                tot[n] += len(hit)
                detail.setdefault(tf.stem, {})[n] = {
                    "windows": len(wins), "lines": len(lines), "values": len(want), "read_exactly": len(hit),
                }  # fmt: skip
        res["reporter"] = {"values": values, **{n: tot[n] for n in refiners}, "detail": detail}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        if k == "_wrong_readings":
            print(k, json.dumps(v))
            continue
        print(k, json.dumps(v) if k != "reporter" else json.dumps({x: y for x, y in v.items() if x != "detail"}))


if __name__ == "__main__":
    main()
