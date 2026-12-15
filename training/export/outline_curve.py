"""Operating curves of an exported outline model: how many documents are found and how many are right at a given false-outline rate.

    uv run python -m export.outline_curve --model m.onm --out curve.json NAME=DIR[:neg] ...

Every set is run through the exported (fp16-rounded) weights. For each picture the picture-level score is taken two ways: the presence
probability alone, and the composite confidence of `extract` (presence x mean seg x corner support), which is what the guided search
thresholds today. Thresholds are set on the negative sets (pictures without a document: names ending `:neg`) at the requested false-outline
rates; for each positive set the table gives the share accepted ("found") and the shares whose worst corner lies within 1, 2 and 5 % of the
picture diagonal ("s1", "s2", "s5"). Planes models need `planes.npy` beside each set (see train.outline.load_set).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from export.container import read_container
from export.outline import Folded
from models.outline import corner_error, extract
from train.outline import canvas_of, canvas_of_dump, load_set, normalize, plane_channels, scaled_wh

RATES = (0.005, 0.01, 0.02, 0.05)


def score_set(net: Folded, cfg: dict, d: str, planes: bool | str, sel: list[int] | None = None) -> dict:
    imgs, cors, pres, meta, whs, *pl = load_set(d, planes)
    C = cfg["canvas"]
    post = {**(cfg.get("postprocess") or {}), "present_threshold": 0.0}
    rows = []
    for i in range(0, len(imgs), 64):
        pk = torch.from_numpy(np.array(pl[0][i : i + 64])) if pl else None
        if sel is not None:
            xc, org = canvas_of_dump(pk, whs[i : i + 64], C, sel)
        else:
            xc, org = canvas_of(torch.from_numpy(np.array(imgs[i : i + 64])), whs[i : i + 64], C, pk)
        with torch.no_grad():
            out = {k: v.numpy() for k, v in net.forward(normalize(xc)).items()}
        org = org.numpy()
        for j in range(xc.shape[0]):
            r = extract(out["seg"][j, 0], out["corner"][j, 0], out["offset"][j], float(out["present"][j, 0]), cfg, post)
            pp = 1 / (1 + np.exp(-float(out["present"][j, 0])))
            mx = None
            if pres[i + j] and r is not None:
                sw = scaled_wh(whs[i + j : i + j + 1], C)[0]
                truth = np.clip(cors[i + j] * sw + org[j], 0, C) - org[j]
                mx = corner_error(r["quad"] - org[j], truth, tuple(int(v) for v in sw))[1]
            rows.append({"pp": pp if r is not None else 0.0, "conf": r["confidence"] if r else 0.0, "pos": bool(pres[i + j]), "mx": mx})
    return {"rows": rows}


def table(rows: list[dict], key: str, thr: float) -> dict:
    pos = [r for r in rows if r["pos"]]
    if not pos:
        return {}
    acc = [r for r in pos if r[key] > thr]
    f = lambda t: round(sum(1 for r in acc if r["mx"] is not None and r["mx"] <= t) / len(pos), 3)  # noqa: E731
    return {"n": len(pos), "found": round(len(acc) / len(pos), 3), "s1": f(0.01), "s2": f(0.02), "s5": f(0.05)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out")
    ap.add_argument("sets", nargs="+", help="NAME=DIR or NAME=DIR:neg")
    a = ap.parse_args()
    manifest, tensors = read_container(a.model)
    cfg = manifest["config"]
    net = Folded({**cfg}, {k: torch.from_numpy(v) for k, v in tensors.items()})
    sel = plane_channels(cfg["planes"]) if cfg.get("planes") else None  # planes come from the library dumper: only sets that have a dump can be scored
    planes = "dump" if sel is not None else cfg.get("in_ch", 3) > 3
    data, neg = {}, []
    for spec in a.sets:
        name, d = spec.split("=", 1)
        if d.endswith(":neg"):
            d = d[:-4]
            neg.append(name)
        data[name] = score_set(net, cfg, d, planes, sel)["rows"]
    res: dict = {"model": str(a.model), "negatives": neg, "curves": {}}
    for key in ("pp", "conf"):
        allneg = sorted(r[key] for n in neg for r in data[n])
        res["curves"][key] = {}
        for rate in RATES:
            thr = allneg[max(0, int(len(allneg) * (1 - rate)) - 1)] if allneg else 0.5
            thr += 1e-6
            res["curves"][key][f"fp{rate * 100:g}"] = {"threshold": round(thr, 5), "sets": {n: table(rows, key, thr) for n, rows in data.items() if n not in neg}}
    res["negatives_n"] = len(allneg)
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    # compact printout
    for key in ("pp", "conf"):
        for k, v in res["curves"][key].items():
            print(key, k, "thr", v["threshold"])
            for n, t in v["sets"].items():
                if t:
                    print(f"   {n:14s} n={t['n']:5d} found {t['found']:.3f} s1 {t['s1']:.3f} s2 {t['s2']:.3f} s5 {t['s5']:.3f}")


if __name__ == "__main__":
    main()
