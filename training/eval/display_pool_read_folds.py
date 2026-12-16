#!/usr/bin/env python3
"""Out-of-fold reading table for the fold display recognizers.

    python -m eval.display_pool_read_folds --pool POOL --dump DUMP.json --fold-recognizer 0=CKPT 1=CKPT 2=CKPT 3=CKPT
        --reference NAME=CKPT --out OUT.json [--curve-dir DIR ...] [--reporter DIR --reporter-finder CKPT@LONG --reporter-refiner CKPT --reporter-recognizer NAME=CKPT]

Every pool photograph with text truth is read by the fold model that never saw its fold (and by the reference recognizers, same crops), twice:
on its truth boxes (the ceiling when detection is perfect) and on the lines the fold refiner found (the dump of `eval.display_pool_oof`). Values
exact, found, line CER per source and pooled follow `eval.display_pool_read` (same matching, same crop rule: a margin of 0.5 / 0.25 of the
line height). Each reading also records the line's raw confidence (mean over the emitted characters of the maximum softmax probability in
its run, the container's rule), so the reporting curve can be judged out of fold: for fold F a monotone curve is fitted on the other folds'
out-of-fold readings (`eval.calibrate.fit_map`) and ECE (15 equal bins) is measured on fold F's.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval.calibrate import apply_map, ece, fit_map
from eval.display_pool_read import Tally, match, squash
from eval.ms_lines import load_model
from models.crnn import input_height
from train.data import to_input


class Reader:
    def __init__(self, ckpt: str, mx: float, my: float, device: str = "cuda"):
        self.model, ck = load_model(ckpt, device)
        self.charset = ck["charset"]
        self.h = input_height(self.model.config)
        self.mx, self.my, self.device = mx, my, device

    @torch.no_grad()
    def read(self, img: Image.Image, boxes: list) -> list[tuple[str, float]]:
        out = []
        for b in boxes:
            hh = max(1.0, b[3] - b[1])
            box = (
                int(max(0, b[0] - self.mx * hh)), int(max(0, b[1] - self.my * hh)),
                int(min(img.width, b[2] + self.mx * hh)), int(min(img.height, b[3] + self.my * hh)),
            )  # fmt: skip
            if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                out.append(("", 0.0))
                continue
            crop = img.crop(box).resize((max(8, round((box[2] - box[0]) * self.h / (box[3] - box[1]))), self.h), Image.BICUBIC)
            x = torch.from_numpy(np.asarray(crop, dtype=np.uint8).copy())[None, None]
            lg = self.model(to_input(x, self.device), torch.tensor([crop.width])).float().cpu()[0, : self.model.out_len(crop.width)]
            out.append(self.decode(lg))
        return out

    def decode(self, lg: torch.Tensor) -> tuple[str, float]:
        p = lg.softmax(-1)
        ids = p.argmax(-1).tolist()
        mx = p.max(-1).values.tolist()
        text, confs, prev, cur = [], [], 0, None
        for i, m in zip(ids, mx, strict=True):
            if i != 0 and i != prev:
                text.append(self.charset[i])
                confs.append([m])
                cur = confs[-1]
            elif i != 0 and i == prev and cur is not None:
                cur.append(m)
            prev = i
        conf = float(np.mean([max(c) for c in confs])) if confs else 0.0
        return "".join(text), conf


def wrong_kind(r: str, t: str) -> str:
    return "point" if r.replace(".", "") == t.replace(".", "") else "length" if len(r) != len(t) else "substitution"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--fold-recognizer", nargs="+", required=True, help="F=CKPT")
    ap.add_argument("--reference", nargs="*", default=[], help="NAME=CKPT, read every photograph")
    ap.add_argument("--margin-x", type=float, default=0.5)
    ap.add_argument("--margin-y", type=float, default=0.25)
    ap.add_argument("--reporter", help="directory with img/photoN.jpg and truth/photoN.txt (values only); photographs that are in no fold")
    ap.add_argument("--reporter-finder", help="CKPT@LONG, a window finder that never saw them")
    ap.add_argument("--reporter-refiner", action="append", default=[], help="NAME=CKPT")
    ap.add_argument("--reporter-recognizer", action="append", default=[], help="NAME=CKPT")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--expand", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = Path(a.pool)
    dump = json.loads(Path(a.dump).read_text())
    foldrd = {int(s.split("=")[0]): Reader(s.split("=", 1)[1], a.margin_x, a.margin_y) for s in a.fold_recognizer}
    refrd = {s.split("=")[0]: Reader(s.split("=", 1)[1], a.margin_x, a.margin_y) for s in a.reference}
    tallies: dict = {}
    wrong: dict = {}
    recs: list[dict] = []  # one per truth line x variant x recognizer, for the calibration check
    for pid, d in dump.items():
        t = json.loads((pool / "truth" / f"{pid}.json").read_text())
        texts = [ln.get("text") for ln in t["lines"]]
        if not any(texts):
            continue
        img = Image.open(pool / "pages" / t["image"]).convert("L")
        truth, fold = d["truth"], d["fold"]
        if fold not in foldrd:
            continue
        variants = {"truth boxes": ({i: i for i in range(len(truth))}, truth), "fold refiner lines": (match(truth, d["lines"]["oofref"]), d["lines"]["oofref"])}
        for rname, rd in {"fold model": foldrd[fold], **refrd}.items():
            for vname, (mt, boxes) in variants.items():
                reads = rd.read(img, boxes)
                for i, text in enumerate(texts):
                    if not text:
                        continue
                    j = mt.get(i)
                    found = j is not None
                    read, conf = reads[j] if found else ("", 0.0)
                    for key in ("ALL", f"source:{d['source']}", f"pool:{pid.split('__')[0]}"):
                        tallies.setdefault((rname, vname, key), Tally()).add(text, found, read)
                    if found:
                        recs.append({"rec": rname, "variant": vname, "fold": fold, "conf": conf, "right": squash(read) == squash(text)})
                        if squash(read) != squash(text):
                            k = wrong_kind(squash(read), squash(text))
                            wrong.setdefault(f"{rname}|{vname}", {}).setdefault(k, 0)
                            wrong[f"{rname}|{vname}"][k] += 1
    res = {f"{r}|{v}|{k}": t.row() for (r, v, k), t in sorted(tallies.items())}
    res["_wrong_readings"] = wrong
    # ECE: raw, and a curve fitted on the other folds' out-of-fold readings
    ece_rows: dict = {}
    for rname in {r["rec"] for r in recs}:
        for vname in ("truth boxes", "fold refiner lines"):
            sub = [r for r in recs if r["rec"] == rname and r["variant"] == vname]
            if len(sub) < 30:
                continue
            conf = np.array([r["conf"] for r in sub])
            ok = np.array([r["right"] for r in sub], dtype=float)
            row = {"lines": len(sub), "accuracy": round(float(ok.mean()), 4), "ece_raw": round(ece(conf, ok), 4)}
            if rname == "fold model":
                cal = np.zeros(len(sub))
                per = {}
                for f in range(4):
                    m = np.array([r["fold"] == f for r in sub])
                    if m.sum() < 5 or (~m).sum() < 30:
                        continue
                    knots = fit_map(conf[~m], ok[~m])
                    cal[m] = [apply_map(c, knots) for c in conf[m]]
                    per[f] = {"lines": int(m.sum()), "ece_raw": round(ece(conf[m], ok[m]), 4), "ece_other_folds_curve": round(ece(cal[m], ok[m]), 4)}
                row["ece_other_folds_curve"] = round(ece(cal, ok), 4)
                row["per_fold"] = per
            ece_rows[f"{rname}|{vname}"] = row
    res["_ece"] = ece_rows
    Path(a.out).with_suffix(".records.json").write_text(json.dumps([r for r in recs if r["rec"] == "fold model"]), encoding="utf-8")
    if a.reporter and a.reporter_finder:
        from eval import display_pool_oof
        from eval.det_refiner import crop_box
        from eval.display_pool_oof import MARGIN, load_refiner, read_lines
        from eval.display_windows import Proposer

        display_pool_oof.EXPAND = a.expand
        finder = Proposer("rep=" + a.reporter_finder, "cuda")
        refiners = {n: load_refiner(p) for n, p in (s.split("=", 1) for s in a.reporter_refiner)}
        recs_rep = {n: Reader(p, a.margin_x, a.margin_y) for n, p in (s.split("=", 1) for s in a.reporter_recognizer)}
        rep = Path(a.reporter)
        tot = {(rn, cn): 0 for rn in refiners for cn in recs_rep}
        values = 0
        for tf in sorted((rep / "truth").glob("*.txt")):
            want = [squash(v) for v in tf.read_text().split() if v]
            img = Image.open(next(iter((rep / "img").glob(tf.stem + ".*")))).convert("L")
            wins = finder.propose(img, a.thr, {})
            values += len(want)
            for rn, (model, dev) in refiners.items():
                preds = [read_lines(model, img, crop_box(b, img.size, MARGIN), dev) for b in wins]
                lines = np.concatenate(preds).tolist() if preds else []
                for cn, rd in recs_rep.items():
                    got = {squash(t) for t, _ in rd.read(img, lines)}
                    tot[(rn, cn)] += sum(v in got for v in want)
        res["reporter"] = {"values": values, **{f"{rn} x {cn}": n for (rn, cn), n in tot.items()}}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
