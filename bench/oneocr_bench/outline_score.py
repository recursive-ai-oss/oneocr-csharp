"""Score document outline finders on a real-photo set (outline-real-eval-v1).

    python -m oneocr_bench.outline_score --truth DIR --run hough=OUT1 --run vision=OUT2 [--min-conf hough=0.6] [--md report.md]

DIR holds `index.json` (one record per picture: id, width, height, corners or null, kind, source, classes, edge_contrast).
Each run directory holds `<id>.json` = {"quad": [[x, y] x 4] | null, "confidence": c}, in picture pixels, y down.

Metrics per run (pictures with a document):
  found        a quad was returned (above the run's minimum confidence)
  s1/s2/s5     found and the worst corner is within 1% / 2% / 5% of the picture diagonal
               (a missing quad counts as a failure)
  worst        worst-corner error as a share of the diagonal: median and mean over found quads
  mean4        mean of the four corner errors, same shares
  capped       mean worst-corner error over all documents with each error capped at 25% and a miss counted as 25%
  iou          mean intersection over union of the quad and the truth (a miss counts 0)
Pictures without a document: outlines returned, and how many of those cover less than 90% of the picture
(a quad over nearly the whole picture means "no outline" to the library and is counted apart).
The quad is compared with the truth under the best of the four cyclic corner orders, so a method that starts at another
corner is not punished; both are read clockwise.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CAP = 0.25


def area(q):
    return 0.5 * abs(sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4)))


def clip(subject, clipper):
    """Sutherland-Hodgman: subject polygon clipped by a convex polygon (counter-clockwise or clockwise, any orientation)."""

    def inside(p, a, b, sign):
        return sign * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) >= 0

    def inter(p, q, a, b):
        x1, y1, x2, y2, x3, y3, x4, y4 = p[0], p[1], q[0], q[1], a[0], a[1], b[0], b[1]
        d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(d) < 1e-12:
            return q
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / d
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

    s = 1 if sum(clipper[i][0] * clipper[(i + 1) % len(clipper)][1] - clipper[(i + 1) % len(clipper)][0] * clipper[i][1] for i in range(len(clipper))) > 0 else -1
    out = list(subject)
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        inp, out = out, []
        if not inp:
            break
        prev = inp[-1]
        for cur in inp:
            if inside(cur, a, b, s):
                if not inside(prev, a, b, s):
                    out.append(inter(prev, cur, a, b))
                out.append(cur)
            elif inside(prev, a, b, s):
                out.append(inter(prev, cur, a, b))
            prev = cur
    return out


def poly_area(p):
    return 0.5 * abs(sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))) if len(p) >= 3 else 0.0


def iou(a, b):
    inter = poly_area(clip([tuple(p) for p in a], [tuple(p) for p in b]))
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def best_errors(truth, quad):
    """Corner distances under the best cyclic order (smallest worst corner)."""
    best = None
    for s in range(4):
        d = [math.dist(truth[i], quad[(i + s) % 4]) for i in range(4)]
        if best is None or max(d) < max(best):
            best = d
    return best


def pct(vals, p):
    if not vals:
        return float("nan")
    v = sorted(vals)
    k = (len(v) - 1) * p
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def score(records, run, min_conf):
    docs = [r for r in records if r["corners"]]
    nodocs = [r for r in records if not r["corners"]]
    found = s1 = s2 = s5 = 0
    worst, mean4, capped, ious = [], [], [], []
    for r in docs:
        d = run.get(r["id"])
        q = d["quad"] if d and d.get("quad") and d.get("confidence", 1.0) >= min_conf else None
        diag = math.hypot(r["width"], r["height"])
        if q is None:
            capped.append(CAP)
            ious.append(0.0)
            continue
        e = [x / diag for x in best_errors(r["corners"], q)]
        found += 1
        w = max(e)
        worst.append(w)
        mean4.append(sum(e) / 4)
        capped.append(min(CAP, w))
        ious.append(iou(r["corners"], q))
        s1 += w <= 0.01
        s2 += w <= 0.02
        s5 += w <= 0.05
    fo = part = 0
    for r in nodocs:
        d = run.get(r["id"])
        q = d["quad"] if d and d.get("quad") and d.get("confidence", 1.0) >= min_conf else None
        if q is not None:
            fo += 1
            if area(q) < 0.9 * r["width"] * r["height"]:
                part += 1
    n = len(docs)
    return {
        "n": n, "found": found, "s1": s1, "s2": s2, "s5": s5,
        "worst_med": pct(worst, 0.5), "worst_mean": sum(worst) / len(worst) if worst else float("nan"),
        "mean4_med": pct(mean4, 0.5), "capped": sum(capped) / n if n else float("nan"), "iou": sum(ious) / n if n else float("nan"),
        "nodoc_n": len(nodocs), "false": fo, "false_part": part,
    }


def fmt_row(name, m):
    p = lambda a: f"{100 * a / m['n']:.1f}" if m["n"] else "-"
    return (f"| {name} | {m['n']} | {p(m['found'])} | {p(m['s1'])} | {p(m['s2'])} | {p(m['s5'])} | {100 * m['worst_med']:.2f} | {100 * m['worst_mean']:.2f} | "
            f"{100 * m['mean4_med']:.2f} | {100 * m['capped']:.2f} | {m['iou']:.3f} | {m['false']}/{m['nodoc_n']} ({m['false_part']}) |")


HEAD = ("| method | docs | found % | s1 % | s2 % | s5 % | worst med % | worst mean % | mean4 med % | capped mean % | IoU | false outlines (partial) |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="name=DIR")
    ap.add_argument("--min-conf", action="append", default=[], help="name=value")
    ap.add_argument("--md", type=Path)
    a = ap.parse_args()
    recs = json.loads((a.truth / "index.json").read_text())
    runs = {}
    for spec in a.run:
        name, d = spec.split("=", 1)
        runs[name] = {p.stem: json.loads(p.read_text()) for p in Path(d).glob("*.json") if p.stem != "timing"}
    mc = {s.split("=")[0]: float(s.split("=")[1]) for s in a.min_conf}
    out = []
    groups = [("all", lambda r: True)]
    for c in ("tilt", "pale", "hidden", "glare"):
        groups.append((f"class {c}", lambda r, c=c: c in r["classes"]))
    for k in ("card", "receipt", "paper"):
        groups.append((f"kind {k}", lambda r, k=k: r["kind"] == k))
    for s in ("midv2020", "commons"):
        groups.append((f"source {s}", lambda r, s=s: r["source"] == s))
    for gname, pred in groups:
        sel = [r for r in recs if pred(r) and (r["corners"] or gname in ("all",) or gname.startswith("source"))]
        if not any(r["corners"] for r in sel):
            continue
        out.append(f"\n### {gname}\n\n{HEAD}")
        for name, run in runs.items():
            out.append(fmt_row(name, score(sel, run, mc.get(name, 0.0))))
    text = "\n".join(out) + "\n"
    print(text)
    if a.md:
        a.md.write_text(text)


if __name__ == "__main__":
    main()
