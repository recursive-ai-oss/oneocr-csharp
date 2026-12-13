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
from train.outline import canvas_of, load_set, normalize, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("sets", nargs="+")
    a = ap.parse_args()
    manifest, tensors = read_container(a.model)
    cfg = manifest["config"]
    net = Folded({**cfg}, {k: torch.from_numpy(v) for k, v in tensors.items()})
    C = cfg["canvas"]
    res = {}
    for spec in a.sets:
        name, d = spec.split("=", 1)
        imgs, cors, pres, meta, whs = load_set(d)
        rows = []
        for i in range(0, len(imgs), 128):
            xc, org = canvas_of(torch.from_numpy(np.array(imgs[i : i + 128])), whs[i : i + 128], C)
            with torch.no_grad():
                out = {k: v.numpy() for k, v in net.forward(normalize(xc)).items()}
            org = org.numpy()
            for j in range(xc.shape[0]):
                r = extract(out["seg"][j, 0], out["corner"][j, 0], out["offset"][j], float(out["present"][j, 0]), cfg, cfg.get("postprocess"))
                rec = {"present": bool(pres[i + j]), "found": r is not None, "p": r["confidence"] if r else 0.0, "m": meta[i + j]}
                if pres[i + j] and r is not None:
                    truth = np.clip(cors[i + j] * whs[i + j] + org[j], 0, C) - org[j]
                    rec["mean"], rec["max"] = corner_error(r["quad"] - org[j], truth, tuple(meta[i + j]["size"]))
                rows.append(rec)
        s = summarize(rows)
        res[name] = {"positives": s["all"], "false_positive": s["negatives"], "groups": {k: v for k, v in s.items() if k not in ("all", "negatives") and v}}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
