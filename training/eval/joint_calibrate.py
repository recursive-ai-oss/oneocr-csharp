"""Confidence calibration of joint-recognizer checkpoints: a per-script curve fitted on the calibration line sets, ECE on every validation set.

    uv run python -m eval.joint_calibrate CONFIG.yaml --calib-dir DIR --model NAME=CKPT [--model ...] --out OUT_DIR [--crops NAME=DIR ...]

Fit sets (calibration splits only, none of them a training or validation set of the run): `lines/{calib,calib_receipt,calib6}` of
configs/lines-joint-calib.yaml (weight 1 each), CORD calibration crops (weight 8, as for the earlier recognizers), the engine line crops of the
calibration receipt photos (weight 1) and the display calibration lines `display/disp_*-s*` (weight 4: one word per line against several in
prose). Container contract as eval/calibrate.py: raw = mean over a word's characters of the largest softmax probability in the character's run,
isotonic map per script, at most 64 knots. ECE (15 equal bins, word level) is reported raw and calibrated per validation set of the config's
`extra_val`, plus any `--crops` (evaluation-only sets). Writes OUT_DIR/<name>/{calibration.json,ece.json}.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from data import charset as cs
from eval.calibrate import SCRIPTS, calibrated, ece, fit_map, word_samples
from eval.confidence import hypotheses
from models import build
from train.data import LineSet, ShardedPackSet

BASE = Path(__file__).resolve().parents[1]


def load_set(path: str, charset: list[str], height: int, limit: int | None):
    if "*" in path:
        return ShardedPackSet(sorted(Path(path).parent.glob(Path(path).name)), charset, limit=limit, height=height)
    return LineSet(Path(path), charset, limit=limit, height=height)


def samples_of(model, data, charset) -> list:
    return word_samples(hypotheses(model, data, charset, "cuda"))


def fit(samples: list) -> dict:
    cal = {"raw": "word-mean-max-run", "scripts": {}}
    for s in SCRIPTS.values():
        g = [x for x in samples if x[0] == s]
        cal["scripts"][s] = fit_map(np.array([x[1] for x in g]), np.array([x[2] for x in g]))
    return cal


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--crops", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--display-weight", type=int, default=4)
    ap.add_argument("--limit", type=int, default=3000)
    a = ap.parse_args()
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(a.config).read_text(encoding="utf-8")))))
    charset = cs.load(BASE / cfg["charset"])
    cd = Path(a.calib_dir)
    fit_sets = {
        "calib": (str(cd / "lines/calib"), 1), "calib_receipt": (str(cd / "lines/calib_receipt"), 1), "calib6": (str(cd / "lines/calib6"), 1),
        "calib_cord": (os.path.expandvars("${ONEOCR_CORD}/calib/finder"), 8), "gen_calib": (os.path.expandvars("${ONEOCR_GEN}/crops/calib/finder"), 1),
        "calib_display": (str(cd / "display/disp_*-s*"), a.display_weight),
    }
    val_sets = {"val": str(Path(cfg["data_dir"]) / "val")} | dict(cfg["extra_val"]) | dict(c.split("=", 1) for c in a.crops)
    for spec in a.model:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location="cuda", weights_only=False)
        model = build(ck["config"]).cuda()
        model.load_state_dict(ck["model"])
        model.eval()
        h = int(ck["config"].get("input_height", 32))
        samples, counts = [], {}
        for sn, (p, w) in fit_sets.items():
            s = samples_of(model, load_set(p, charset, h, None), charset)
            counts[sn] = {"words": len(s), "weight": w, "accuracy": round(sum(x[2] for x in s) / max(1, len(s)), 4)}
            samples += s * w
        cal = fit(samples)
        report = {}
        for sn, p in val_sets.items():
            s = samples_of(model, load_set(p, charset, h, a.limit), charset)
            ok = np.array([x[2] for x in s], dtype=float)
            report[sn] = {"words": len(s), "accuracy": round(float(ok.mean()), 4), "ece_raw": round(ece(np.array([x[1] for x in s]), ok), 4),
                          "ece_calibrated": round(ece(calibrated(s, cal), ok), 4)}  # fmt: skip
        out = Path(a.out) / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "calibration.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")
        (out / "ece.json").write_text(json.dumps({"fit_sets": counts, "ece": report}, indent=1), encoding="utf-8")
        worst = max(report.items(), key=lambda kv: kv[1]["ece_calibrated"])
        print(json.dumps({"model": name, "fit": counts, "worst": worst}), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
