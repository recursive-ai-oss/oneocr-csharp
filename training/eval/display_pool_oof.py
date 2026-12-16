#!/usr/bin/env python3
"""Out-of-fold evaluation of display window finders over the pool of real display photographs.

    python -m eval.display_pool_oof --pool POOL --fold-model 0=CKPT 1=CKPT ... [--model NAME=CKPT@LONG ...] [--refiner FILE]
        [--docs NAME=DIR:N ...] [--thr 0.5 0.3] --out FILE.json

POOL is the output of `gen.display_pool_folds pool` (`pages/`, `truth/`, `folds.json`). Each photograph is scored by the model of its fold:
the only model that did not train on it (`oof`). Every `--model` (a finder trained on other data, for example the exported
finder this one replaces) scores every photograph as a reference; a model that saw some of the pool is a reference row, not an
out-of-fold one. Per source, per pool of origin and pooled:

  covered     readouts with at least 0.8 of their box inside a proposed window grown by the refiner's crop margin (0.15)
  tight       covered by a window at most 6 times the readout's area (the refiner reads it at a useful size)
  windows, false  windows per photograph, and those with no truth readout half inside
  recall      with `--refiner`: the refiner reads every grown window at 512 px and its text lines are matched to the truth lines (IoU 0.5,
              one to one); extras are lines with no partner. A missed window costs recall, as in the engine.

False windows are also counted on document pages (`--docs`, expected 0) and on window-free tiles cut from the held-out photographs
(printed labels, buttons: pictures with no display).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from eval.det_display_recall import load as load_pt
from eval.det_refiner import crop_box
from eval.detect import eval_boxes, match_flags, raw_maps, text_boxes
from eval.display_windows import Proposer, box_of, find_images, ga, grow, inside
from gen.display_scan_crops import inter, tiles

MARGIN = 0.15


TEXT_THR, EXPAND = 0.3, 0.4  # the refiner container's post-processing; `--text-thr` / `--expand` sweep them


TILE_MIN = 0.0
REF_LONG = 512


def read_lines(refiner, img: Image.Image, box, device: str) -> np.ndarray:
    lines = read_once(refiner, img, box, device)
    if TILE_MIN and max(box[2] - box[0], box[3] - box[1]) >= TILE_MIN:
        # a second look at four overlapping tiles of a big window, each read at the same input size, so small readouts are magnified; a line
        # that ends on a cut the tile made (not on the window's own edge) is partial and is dropped
        w, h = box[2] - box[0], box[3] - box[1]
        tw, th = 0.6 * w, 0.6 * h
        extra = []
        for ox in (0.0, 0.4):
            for oy in (0.0, 0.4):
                tb = [box[0] + ox * w, box[1] + oy * h, box[0] + ox * w + tw, box[1] + oy * h + th]
                for ln in read_once(refiner, img, tb, device):
                    cut = (ox > 0 and ln[0] < tb[0] + 3) or (ox == 0 and ln[2] > tb[2] - 3) or (oy > 0 and ln[1] < tb[1] + 3) or (oy == 0 and ln[3] > tb[3] - 3)
                    if not cut:
                        extra.append(ln)
        if extra:
            lines = np.concatenate([lines.reshape(-1, 4), np.array(extra, np.float32).reshape(-1, 4)])
    return lines


def read_once(refiner, img: Image.Image, box, device: str) -> np.ndarray:
    c = img.crop(tuple(box))
    if c.width < 16 or c.height < 16:
        return np.zeros((0, 4), np.float32)
    m = raw_maps(refiner, c, device=device, long_side=REF_LONG)
    return text_boxes(m["prob"], TEXT_THR, EXPAND)[0] / m["scale"] + np.array([box[0], box[1], box[0], box[1]], np.float32)


def merge_lines(pred: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """One box per readout when windows overlap: a line that overlaps an earlier, larger one by IoU >= thr is dropped."""
    if len(pred) < 2:
        return pred
    order = np.argsort(-((pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])))
    keep: list[int] = []
    for i in order:
        a = pred[i]
        ok = True
        for j in keep:
            b = pred[j]
            ix, iy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            if ix > 0 and iy > 0:
                inter = ix * iy
                if inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter) >= thr:
                    ok = False
                    break
        if ok:
            keep.append(int(i))
    return pred[sorted(keep)]


def load_refiner(path: str):
    if path.endswith(".onm"):
        from eval.detect_fp16 import ContainerModel

        return ContainerModel(Path(path)), "cpu"
    return load_pt(path), "cuda"


class Acc:
    def __init__(self):
        self.v = dict.fromkeys(("photos", "readouts", "covered", "strict", "tight", "windows", "false", "lt", "lf", "lx"), 0)

    def add(self, **kw):
        for k, x in kw.items():
            self.v[k] += x

    def row(self, refiner: bool) -> dict:
        v, n = self.v, max(1, self.v["photos"])
        r = {
            "photos": v["photos"], "readouts": v["readouts"],
            "covered_pct": round(100 * v["covered"] / max(1, v["readouts"]), 1),
            "tight_pct": round(100 * v["tight"] / max(1, v["readouts"]), 1),
            "windows_per_photo": round(v["windows"] / n, 2), "false_per_photo": round(v["false"] / n, 2),
        }  # fmt: skip
        if refiner:
            r["line_recall_pct"] = round(100 * v["lf"] / max(1, v["lt"]), 1)
            r["extras_per_photo"] = round(v["lx"] / n, 2)
        return r


def main() -> None:
    global TEXT_THR, EXPAND, TILE_MIN, REF_LONG
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--fold-model", nargs="+", required=True, help="F=CKPT, the model that did not train on fold F")
    ap.add_argument("--model", action="append", default=[], help="NAME=CKPT@LONG reference finders that score every photograph")
    ap.add_argument("--refiner", help="reference refiner, a checkpoint (.pt) or container (.onm), reads the windows of every photograph")
    ap.add_argument("--refiner-name", default="ref")
    ap.add_argument("--fold-refiner", nargs="+", help="F=CKPT, the refiner that did not train on fold F (out of fold)")
    ap.add_argument("--dump", help="write the windows and the refiners' lines of every photograph (first threshold) to this file")
    ap.add_argument("--docs", action="append", default=[])
    ap.add_argument("--thr", type=float, nargs="+", default=[0.5])
    ap.add_argument("--long", type=int, default=512)
    ap.add_argument("--kind", default="", help="`scan`: the finder reads the whole photograph and the page-scan tiles (eval.display_windows)")
    ap.add_argument("--refiner-long", type=int, default=512, help="long side the refiner reads a window at (trained at 512)")
    ap.add_argument("--refiner-tiles", type=float, default=0.0,
                    help="windows whose long side is at least this many pixels are also read in four overlapping tiles (0.6 of the side), each at the refiner's input size")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-folds", type=int, nargs="+", help="score only the photographs of these folds")
    ap.add_argument("--out", required=True)
    ap.add_argument("--missed", help="write the readouts the out-of-fold windows do not cover (first threshold) to this file")
    ap.add_argument("--text-thr", type=float, default=TEXT_THR)
    ap.add_argument("--expand", type=float, default=EXPAND)
    a = ap.parse_args()
    TEXT_THR, EXPAND, TILE_MIN, REF_LONG = a.text_thr, a.expand, a.refiner_tiles, a.refiner_long
    pool = Path(a.pool)
    meta = json.loads((pool / "folds.json").read_text())
    oof = {int(f): Proposer(f"oof{f}={p}@{a.long}" + (f":{a.kind}" if a.kind else ""), a.device) for f, p in (s.split("=", 1) for s in a.fold_model)}
    refs = [Proposer(s, a.device) for s in a.model]
    # refiners: name -> {fold or None: (model, device)}. The reference refiner (trained before the folds) reads every window; the fold
    # refiners read only the windows of the photographs of their own fold.
    refiners: dict = {}
    if a.refiner:
        refiners[a.refiner_name] = {None: load_refiner(a.refiner)}
    if a.fold_refiner:
        refiners["oofref"] = {int(f): load_refiner(p) for f, p in (s.split("=", 1) for s in a.fold_refiner)}
    dump: dict = {}
    acc: dict = {}
    missed: list = []
    neg: dict = {}
    ids = [p for p in sorted(meta["photos"]) if a.only_folds is None or meta["photos"][p]["fold"] in a.only_folds][: a.limit or None]
    for n, pid in enumerate(ids):
        m = meta["photos"][pid]
        t = json.loads((pool / "truth" / f"{pid}.json").read_text())
        img = Image.open(pool / "pages" / t["image"]).convert("RGB")  # colour finders read it as is; gray models convert in prepare
        w, h = img.size
        gt = [box_of(ln["quad"]) for ln in t["lines"]]
        gtb = eval_boxes([sum(([p[0], p[1]] for p in ln["quad"]), []) for ln in t["lines"]])
        props = {"oof": oof[m["fold"]], **{p.name: p for p in refs}}
        for pname, prop in props.items():
            cache: dict = {}
            for thr in a.thr:
                wins = prop.propose(img, thr, cache)
                grown = [grow(b, MARGIN, w, h) for b in wins]
                cov = sum(any(inside(g, x) >= 0.8 for x in grown) for g in gt)
                strict = sum(any(inside(g, x) >= 0.8 for x in wins) for g in gt)
                tight = sum(any(inside(g, x) >= 0.8 and ga(x) <= 6 * ga(g) for x in grown) for g in gt)
                false = sum(not any(inside(g, x) >= 0.5 for g in gt) for x in grown)
                if pname == "oof" and thr == a.thr[0]:
                    for g in gt:
                        if not any(inside(g, x) >= 0.8 for x in grown):
                            missed.append(
                                {
                                    "id": pid,
                                    "source": m["source"],
                                    "readout": [round(v) for v in g],
                                    "windows": [[round(v) for v in x] for x in wins],
                                }
                            )
                kw = dict(photos=1, readouts=len(gt), covered=cov, strict=strict, tight=tight, windows=len(wins), false=false)
                for key in ("ALL", f"source:{m['source']}", f"pool:{m['pool']}"):
                    acc.setdefault((pname, thr, key), Acc()).add(**kw)
                for rname, models in refiners.items():
                    model, rdev = models.get(m["fold"], models.get(None, (None, None)))
                    if model is None:
                        continue
                    preds = [read_lines(model, img, crop_box(b, img.size, MARGIN), rdev) for b in wins]
                    pred = merge_lines(np.concatenate(preds)) if preds else np.zeros((0, 4), np.float32)
                    mp, mg = match_flags(pred, gtb)
                    kw2 = dict(kw, lt=len(gtb), lf=int(mg.sum()), lx=int((~mp).sum()))
                    for key in ("ALL", f"source:{m['source']}", f"pool:{m['pool']}"):
                        acc.setdefault((f"{pname}+{rname}", thr, key), Acc()).add(**kw2)
                    if a.dump and pname == "oof" and thr == a.thr[0]:
                        truth_boxes = [[round(v, 1) for v in g] for g in gtb.tolist()]
                        win_boxes = [[round(v) for v in x] for x in wins]
                        entry = {"source": m["source"], "fold": m["fold"], "windows": win_boxes, "truth": truth_boxes, "lines": {}}
                        d = dump.setdefault(pid, entry)
                        d["lines"][rname] = [[round(float(v), 1) for v in r] for r in pred.tolist()]
            if pname == "oof":  # window-free tiles of this photograph: the finder must stay quiet there
                grid = tiles(w, h)
                apart = [b for b in grid[1:] if inter(b, t["window"]) == 0][:2]
                for b in apart:
                    crop = img.crop(tuple(b))
                    for thr in a.thr:
                        k = neg.setdefault(thr, [0, 0, 0])
                        ws = prop.propose(crop, thr, {})
                        k[0] += 1
                        k[1] += len(ws)
                        k[2] += bool(ws)
        if n % 100 == 0:
            print(n, len(ids), flush=True)
    docs: dict = {}
    for d in a.docs:
        name, rest = d.split("=", 1)
        path, _, cnt = rest.partition(":")
        imgs = find_images(Path(path))
        imgs = imgs[:: max(1, len(imgs) // int(cnt or 100))][: int(cnt or 100)]
        for pname, prop in {"oof0": oof[min(oof)], **{p.name: p for p in refs}}.items():
            for thr in a.thr:
                k = [0, 0]
                for p in imgs:
                    ws = prop.propose(Image.open(p).convert("L"), thr, {})
                    k[0] += len(ws)
                    k[1] += bool(ws)
                docs[f"{name}|{pname}|{thr}"] = {"pages": len(imgs), "false_windows": k[0], "pages_with_window": k[1]}
                print("docs", name, pname, thr, docs[f"{name}|{pname}|{thr}"], flush=True)
    if a.dump:
        Path(a.dump).write_text(json.dumps(dump), encoding="utf-8")
    if a.missed:
        Path(a.missed).write_text(json.dumps(missed), encoding="utf-8")
    res = {f"{p}|{thr}|{k}": v.row(v.v["lt"] > 0) for (p, thr, k), v in sorted(acc.items())}
    res["_window_free_tiles"] = {str(t): {"tiles": k[0], "windows": k[1], "tiles_with_window": k[2]} for t, k in neg.items()}
    res["_docs"] = docs
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for key, r in res.items():
        if key.startswith("_"):
            continue
        print(key, json.dumps(r))
    print("window-free tiles", json.dumps(res["_window_free_tiles"]))


if __name__ == "__main__":
    main()
