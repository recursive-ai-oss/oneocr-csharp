#!/usr/bin/env python3
"""Window recall of boxes already written by an engine run (`display_regions` in each page's JSON), scored like eval.display_windows.

    python -m eval.display_windows_json --set NAME=ROOT --json NAME=RUN_DIR [--exclude FILE] [--out FILE.json]

ROOT is a rd-style root (`pages/`, `truth/`); RUN_DIR holds `<id>.json` per photo with a `display_regions` list of [x0, y0, x1, y1] in
photograph pixels. This is how the engine's own window finding (display windows from the main detector and text clusters, before any
read) is compared with a window finder on the same photographs and the same coverage rule.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from eval.display_windows import box_of, ga, grow, inside


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--json", action="append", required=True)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--exclude")
    ap.add_argument("--out")
    a = ap.parse_args()
    skip = set(Path(a.exclude).read_text().split()) if a.exclude else set()
    runs = dict(j.split("=", 1) for j in a.json)
    res = {}
    for s in a.set:
        name, root = s.split("=", 1)
        root, run = Path(root), Path(runs[name])
        n_truth = cov = tight = strict = wins_n = false = photos = 0
        area = 0.0
        for tf in sorted((root / "truth").glob("*.json")):
            if tf.stem in skip:
                continue
            t = json.loads(tf.read_text())
            pg = next(iter((root / "pages").glob(tf.stem + ".*")), None)
            rj = run / f"{tf.stem}.json"
            if pg is None or not t["lines"] or not rj.exists():
                continue
            w, h = Image.open(pg).size
            gt = [box_of(ln["quad"]) for ln in t["lines"]]
            wins = [list(map(float, b)) for b in json.loads(rj.read_text()).get("display_regions", [])]
            grown = [grow(b, a.margin, w, h) for b in wins]
            n_truth += len(gt)
            cov += sum(any(inside(g, x) >= 0.8 for x in grown) for g in gt)
            strict += sum(any(inside(g, x) >= 0.8 for x in wins) for g in gt)
            tight += sum(any(inside(g, x) >= 0.8 and ga(x) <= 6 * ga(g) for x in grown) for g in gt)
            false += sum(not any(inside(g, x) >= 0.5 for g in gt) for x in grown)
            wins_n += len(wins)
            area += min(1.0, sum(ga(b) for b in wins) / (w * h))
            photos += 1
        n = max(1, photos)
        res[name] = {
            "readouts": n_truth,
            "covered_pct": round(100 * cov / max(1, n_truth), 1),
            "strict_pct": round(100 * strict / max(1, n_truth), 1),
            "tight_pct": round(100 * tight / max(1, n_truth), 1),
            "windows_per_photo": round(wins_n / n, 2),
            "false_per_photo": round(false / n, 2),
            "area_share_pct": round(100 * area / n, 1),
            "photos": photos,
        }
        print(name, json.dumps(res[name]))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
