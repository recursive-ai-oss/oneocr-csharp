"""Evaluates an exported docoutline-v1 container (the fp16-rounded, batch-norm-folded tensors the runtime loads) on prepared sets.

    uv run python -m export.outline_eval --model document-outline.onm name=DIR [name=DIR ...]

Same success definition as the trainer: every corner within 2 % (or 5 %) of the picture diagonal; false positives are negatives that get an outline.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from export.container import read_container
from export.outline import Folded
from models.outline import corner_error, extract
from train.outline import canvas_of, load_set, normalize, scaled_wh, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--conf", action="store_true", help="also write per-picture confidences and the threshold that leaves 1 and 2 percent false outlines on the sets whose name contains 'neg'")
    a = ap.parse_args()
    manifest, tensors = read_container(a.model)
    cfg = manifest["config"]
    net = Folded({**cfg}, {k: torch.from_numpy(v) for k, v in tensors.items()})
    C = cfg["canvas"]
    res = {}
    allconf: dict = {}
    for spec in a.sets:
        name, d = spec.split("=", 1)
        imgs, cors, pres, meta, whs = load_set(d)
        rows = []
        confs: list = []
        for i in range(0, len(imgs), 128):
            xc, org = canvas_of(torch.from_numpy(np.array(imgs[i : i + 128])), whs[i : i + 128], C)
            with torch.no_grad():
                out = {k: v.numpy() for k, v in net.forward(normalize(xc)).items()}
            org = org.numpy()
            for j in range(xc.shape[0]):
                r = extract(out["seg"][j, 0], out["corner"][j, 0], out["offset"][j], float(out["present"][j, 0]), cfg, cfg.get("postprocess"))
                rc = extract(out["seg"][j, 0], out["corner"][j, 0], out["offset"][j], float(out["present"][j, 0]), cfg, {**(cfg.get("postprocess") or {}), "present_threshold": 0.0}) if a.conf else None
                confs.append((float(rc["confidence"]) if rc else 0.0, bool(pres[i + j])))
                rec = {"present": bool(pres[i + j]), "found": r is not None, "p": r["confidence"] if r else 0.0, "m": meta[i + j]}
                if pres[i + j] and r is not None:
                    sw = scaled_wh(whs[i + j : i + j + 1], C)[0]
                    truth = np.clip(cors[i + j] * sw + org[j], 0, C) - org[j]
                    rec["mean"], rec["max"] = corner_error(r["quad"] - org[j], truth, tuple(int(v) for v in sw))
                rows.append(rec)
        s = summarize(rows)
        if a.conf:
            allconf[name] = (confs, [r.get("max") for r in rows])
        res[name] = {"positives": s["all"], "false_positive": s["negatives"], "groups": {k: v for k, v in s.items() if k not in ("all", "negatives") and v}}
    if a.conf:
        negs = sorted(c for n, (cf, _) in allconf.items() if "neg" in n for c, _ in cf)
        res["confidence"] = {"negatives": len(negs)}
        for pct in (0.01, 0.02):
            k = max(0, int(len(negs) * (1 - pct)) - 1)
            thr = negs[k] if negs else 0.5
            res["confidence"][f"threshold_{int(pct * 100)}pct_false"] = round(thr + 1e-6, 4)
            for n, (cf, mx) in allconf.items():
                if "neg" in n or n.startswith("val") or n in ("sleeve",):
                    continue
                pos = [(c, m) for (c, p), m in zip(cf, mx, strict=True) if p]
                if pos:
                    res["confidence"].setdefault(n, {})[f"at_{int(pct * 100)}pct"] = {"found": round(sum(1 for c, _ in pos if c > thr) / len(pos), 3), "success2": round(sum(1 for c, m in pos if c > thr and m is not None and m <= 0.02) / len(pos), 3)}
        for n, (cf, _) in allconf.items():
            res["confidence"].setdefault("quantiles", {})[n] = {q: round(float(np.quantile([c for c, _ in cf], q)), 3) for q in (0.05, 0.25, 0.5, 0.75, 0.95)} if cf else {}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
