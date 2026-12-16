"""Where the truth lines of a page-level display read are lost, per source, from a run made with --scantrace 1 --drops 1.

    python bench/scripts/seg7_window_causes.py ROOT OUT_DIR

ROOT holds the set directories (pages/, truth/) and OUT_DIR the run's output (<set>/<id>.json, <set>/scan.tsv, <set>/<id>.drops.tsv). Each truth line is put in
the first class that fits: found (a final line at IoU >= 0.5); box_off (a final line at 0.3 to 0.5); dropped_by_rule (a page rule removed a line there); lost_after_detect
(the refiner kept a line there and the final page has none); refiner_weak (its line scored under the minimum); refiner_outside (its line's centre was outside every
display region it reported); window_no_lines (a window covers the line and the refiner gave nothing); no_window.
Only the first reading of a page is traced; pages read again at another angle or turn are counted from their first reading.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def box(q: list) -> list[float]:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]


def iou(a: list[float], b: list[float]) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def read_scan(path: Path) -> dict[str, dict]:
    pages: dict[str, dict] = defaultdict(lambda: {"windows": [], "wfound": [], "weak": [], "outside": [], "blocks": 0})
    if not path.exists():
        return pages
    for raw in path.read_text().splitlines():
        parts = raw.split("\t")
        pid, kind = parts[0], parts[1]
        if kind == "page":
            pages[pid]["blocks"] += 1
        if pages[pid]["blocks"] > 1:
            continue
        if kind.startswith("window "):
            pages[pid]["windows"].append([float(c) for c in kind.split()[1].split(",")])
        elif kind in ("wfound", "weak", "outside"):
            pages[pid][kind].append([float(x) for x in parts[2:6]])
    return pages


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    keys = ["found", "box_off", "dropped_by_rule", "lost_after_detect", "refiner_weak", "refiner_outside", "window_no_lines", "no_window"]
    tot: dict[str, Counter] = defaultdict(Counter)
    for sd in sorted(p for p in root.iterdir() if p.is_dir()):
        od = out / sd.name
        if not od.exists():
            continue
        scans = read_scan(od / "scan.tsv")
        g = sd.name.split("__")[0] + (" [eval]" if sd.name.endswith("__eval") else "")
        for tp in sorted((sd / "truth").glob("*.json")):
            hp = od / (tp.stem + ".json")
            final = [l["box"] for l in json.loads(hp.read_text()).get("lines", []) if l.get("box") and (l.get("text") or "").strip()] if hp.exists() else []
            dp = od / (tp.stem + ".drops.tsv")
            drops = [[float(x) for x in r.split("\t")[1:5]] for r in dp.read_text().splitlines() if len(r.split("\t")) >= 5] if dp.exists() else []
            sc = scans.get(tp.stem) or {"windows": [], "wfound": [], "weak": [], "outside": []}
            for line in json.loads(tp.read_text())["lines"]:
                t = box(line["quad"])
                best = max((iou(t, f) for f in final), default=0.0)
                cx, cy = (t[0] + t[2]) / 2, (t[1] + t[3]) / 2
                if best >= 0.5:
                    k = "found"
                elif best >= 0.3:
                    k = "box_off"
                elif any(iou(t, b) >= 0.5 for b in drops):
                    k = "dropped_by_rule"
                elif any(iou(t, b) >= 0.5 for b in sc["wfound"]):
                    k = "lost_after_detect"
                elif any(w[0] <= cx <= w[2] and w[1] <= cy <= w[3] for w in sc["windows"]):
                    k = "refiner_weak" if any(iou(t, b) >= 0.3 for b in sc["weak"]) else "refiner_outside" if any(iou(t, b) >= 0.3 for b in sc["outside"]) else "window_no_lines"
                else:
                    k = "no_window"
                tot[g][k] += 1
    print("source".ljust(24) + "".join(k.rjust(18) for k in keys))
    for g, c in sorted(tot.items()):
        n = max(1, sum(c.values()))
        print(g.ljust(24) + "".join(f"{100 * c[k] / n:.1f}".rjust(18) for k in keys) + f"  (n={n})")


main()
