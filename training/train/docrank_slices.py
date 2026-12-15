# ruff: noqa: E501
"""Dev slices for the candidate ranker: pale and tilted pictures, with candidate recall (is any candidate correct) next to the ranker's choice.

Usage: uv run python -m train.docrank_slices CONFIG.yaml CHECKPOINT [--sets a,b,c] [--json OUT]

Per picture group: n, ceiling (share with some candidate within 2% of the diagonal), argmax (the best-scored candidate is within 2%) and
accepted (argmax within 2% and above the dev_neg threshold for the picture-level false rate), so "no correct candidate" and "wrong choice or
rejected" are separate columns. Pale and tilt come from the data's own metadata and the truth quad, never from the finder's output.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import yaml

from models.docrank import DocRank
from train.docrank import predict, pth, rank_spec
from train.docrank_data import RankSet, best_per_pic, is_pale_meta, threshold_for, tilt_deg

META = {  # pool set -> the picture set whose meta.jsonl carries its flags (ids are indexes into it)
    "rf4-dev": "rf4/dev",
    "synth-val": "val",
    "synth-val-pale": "val-pale",
    "synth-val-hard": "val-hard",
    "midv-dev": "midv/dev",
    "synth-easy": "easy-val",
    "blank-val": "blank-val",
    "easy-val": "easy-val",
}


def groups_for(name: str, cs: RankSet, meta: list[dict]) -> dict[int, list[str]]:
    g: dict[int, list[str]] = {}
    for p in cs.doc_pics:
        info = cs.pics[p]
        m = meta[int(info["id"])] if meta and int(info["id"]) < len(meta) else {}
        tags = ["all"]
        t = tilt_deg(info["truth"])
        if t > 10:
            tags.append("tilt>10")
        if t > 20:
            tags.append("tilt>20")
        if m.get("blank"):
            tags.append("blank")
            # the case a flat bare sheet on a plain table poses: not a narrow receipt strip, not the pale-table tail, table below the paper by a clear margin
            if m.get("sheet") != "receipt" and not m.get("pale_tail") and float(m.get("bg_lum", 0)) <= 185:
                tags.append("blank-core")
        if is_pale_meta(m):
            tags.append("pale")
            if t > 10:
                tags.append("pale+tilt>10")
        if float(m.get("visible", 1) or 1) < 0.8 * float(m.get("area", 1) or 1) or float(m.get("presence", 1) or 1) < 0.95:
            tags.append("partly-hidden")
        tags.append("src:" + info["source"].split("/")[-1][:30])
        g[p] = tags
    return g


def main() -> None:
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(sys.argv[1]).read_text()))))
    ck = torch.load(sys.argv[2], map_location="cuda", weights_only=False)
    model = DocRank(ck["config"]).cuda()
    model.load_state_dict(ck["model"])
    root = pth(cfg["data"]["root"])
    home = pth("${ONEOCR_HOME}/data/outline")
    sets = sys.argv[sys.argv.index("--sets") + 1].split(",") if "--sets" in sys.argv else list(META)
    spec = rank_spec(cfg)
    neg = RankSet(root / cfg["data"]["dev_neg"], **spec)
    pn = predict(model, neg)
    bn = best_per_pic(neg, pn)
    res: dict = {}
    for rate in (0.01, 0.02):
        thr = threshold_for([v[0] for v in bn.values()], len(neg.neg_pics), rate)
        rows: dict = {}
        for name in sets:
            if not (root / name / "cands.jsonl").exists():
                continue
            cs = RankSet(root / name, **spec)
            p = predict(model, cs)
            bd = best_per_pic(cs, p)
            best: dict[int, float] = {}
            for i in range(len(cs)):
                best[int(cs.pic[i])] = min(best.get(int(cs.pic[i]), 9.0), cs.worst[i])
            mp = home / META[name] / "meta.jsonl"
            meta = [json.loads(line) for line in mp.read_text().splitlines()] if mp.exists() else []
            for pic, tags in groups_for(name, cs, meta).items():
                for t in tags:
                    r = rows.setdefault(f"{name}|{t}", {"n": 0, "ceil": 0, "argmax": 0, "accepted": 0, "ceil_miss_src": {}})
                    r["n"] += 1
                    r["ceil"] += best.get(pic, 9.0) <= 0.02
                    ok = pic in bd and bd[pic][1] <= 0.02
                    r["argmax"] += ok
                    r["accepted"] += ok and bd[pic][0] >= thr
        for r in rows.values():
            n = r["n"]
            for m in ("ceil", "argmax", "accepted"):
                r[m] = round(100.0 * r[m] / n, 1)
            r.pop("ceil_miss_src")
        res[f"fp{int(rate * 100)}"] = {"threshold": thr, "rows": rows}
        print(f"== fp{int(rate * 100)} thr {thr:.4f}")
        for k in sorted(rows):
            r = rows[k]
            if r["n"] >= 8:
                print(f"{k:60s} n={r['n']:4d} ceil {r['ceil']:5.1f} argmax {r['argmax']:5.1f} accepted {r['accepted']:5.1f}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
