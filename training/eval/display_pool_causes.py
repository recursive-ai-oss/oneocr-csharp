#!/usr/bin/env python3
"""Why an out-of-fold refiner pass misses a truth readout, split by where the loss happens, with what kind of readout it is.

    python -m eval.display_pool_causes --pool POOL --dump DUMP.json --refiner oofref --out OUT.json [--md OUT.md]

DUMP comes from `eval.display_pool_oof --dump`. A truth line is a *hit* when a found line matches it at IoU 0.5 (one to one). Every other line
gets the first cause that applies:

  no_window    no proposed window holds >= 0.8 of the readout
  no_line      a window holds it but no found line touches it (largest IoU < 0.05)
  box_fails    a found line overlaps it but fails IoU 0.5: shifted (same object, other extent), merged (one line holds it inside a box more than
               twice its area) or split (two lines lie mostly inside it)

Each line also gets: height and width in pixels, height as a share of the photograph's long side, quarter turn (taller than wide), contrast (5th to
95th percentile gray range inside the box), the share of the photograph the readout covers, readouts per photograph, and, for lines inside a window, the
window's area over the readout's area. The table gives the medians for each cause beside the hits, per group.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from eval.display_pool_read import iou, match


def area(b) -> float:
    return max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))


def inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def med(v):
    return round(float(np.median(v)), 3) if v else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--refiner", default="oofref")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md")
    a = ap.parse_args()
    pool = Path(a.pool)
    dump = json.loads(Path(a.dump).read_text())
    meta = json.loads((pool / "folds.json").read_text())["photos"]
    rows = []
    for pid, d in sorted(dump.items()):
        pred = d["lines"].get(a.refiner)
        if pred is None:
            continue
        t = json.loads((pool / "truth" / f"{pid}.json").read_text())
        img = Image.open(pool / "pages" / t["image"]).convert("L")
        W, H = img.size
        arr = np.asarray(img, np.float32)
        truth, wins = d["truth"], d["windows"]
        mt = match(truth, pred)
        for i, b in enumerate(truth):
            x0, y0, x1, y1 = (int(round(v)) for v in (max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])))
            crop = arr[y0 : max(y1, y0 + 1), x0 : max(x1, x0 + 1)]
            lo, hi = np.percentile(crop, [5, 95]) if crop.size else (0, 0)
            holders = [w for w in wins if inter(b, w) / area(b) >= 0.8]
            if i in mt:
                cause = "hit"
            elif not holders:
                cause = "no_window"
            else:
                best = max((iou(b, p) for p in pred), default=0.0)
                if best < 0.05:
                    cause = "no_line"
                else:
                    inside = [p for p in pred if inter(p, b) / area(p) >= 0.6]
                    holder = [p for p in pred if inter(p, b) / area(b) >= 0.8 and area(p) > 2 * area(b)]
                    cause = "split" if len(inside) >= 2 else "merged" if holder else "shifted"
            rows.append({
                "photo": pid, "pool": meta[pid]["pool"], "source": d["source"], "cause": cause, "h": b[3] - b[1], "w": b[2] - b[0],
                "h_share": (b[3] - b[1]) / max(W, H), "turn": (b[3] - b[1]) > (b[2] - b[0]),
                "contrast": float(hi - lo), "cover": area(b) / (W * H), "n_truth": len(truth), "long": max(W, H),
                "win_ratio": (min(area(w) for w in holders) / area(b)) if holders else None, "n_windows": len(wins),
            })  # fmt: skip
    groups = {
        "ALL": lambda r: True,
        "wikimedia_commons": lambda r: r["source"] == "wikimedia_commons",
        "eval2": lambda r: r["pool"] == "eval2",
    }
    out: dict = {}
    for gname, f in groups.items():
        sel = [r for r in rows if f(r)]
        c = Counter(r["cause"] for r in sel)
        stats = {}
        for cause in ("hit", "no_window", "no_line", "shifted", "merged", "split"):
            s = [r for r in sel if r["cause"] == cause]
            stats[cause] = {
                "n": len(s), "h_px": med([r["h"] for r in s]), "w_px": med([r["w"] for r in s]), "h_share": med([r["h_share"] for r in s]),
                "turned_pct": round(100 * sum(r["turn"] for r in s) / max(1, len(s)), 1), "contrast": med([r["contrast"] for r in s]),
                "cover": med([r["cover"] for r in s]), "n_truth": med([r["n_truth"] for r in s]),
                "win_ratio": med([r["win_ratio"] for r in s if r["win_ratio"]]), "long_px": med([r["long"] for r in s]),
            }  # fmt: skip
        out[gname] = {"lines": len(sel), "counts": dict(c), "stats": stats}
    Path(a.out).write_text(json.dumps({"summary": out, "rows": rows}, indent=1))
    lines = []
    for g, v in out.items():
        lines.append(f"\n### {g}: {v['lines']} lines, {v['counts']}\n")
        lines.append("| cause | n | h px | w px | h/long | turned % | contrast | covers photo | readouts/photo | window/readout area | photo long px |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for k, s in v["stats"].items():
            lines.append(f"| {k} | {s['n']} | {s['h_px']} | {s['w_px']} | {s['h_share']} | {s['turned_pct']} | {s['contrast']} | {s['cover']} | {s['n_truth']} | {s['win_ratio']} | {s['long_px']} |")  # fmt: skip
    text = "\n".join(lines)
    print(text)
    if a.md:
        Path(a.md).write_text(text)


if __name__ == "__main__":
    main()
