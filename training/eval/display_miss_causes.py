"""Why a display readout is not found: a cause table per set from a traced page reading.

    python -m eval.display_miss_causes --set NAME=TRUTH_DIR:OUT_DIR [--set ...] [--json OUT] [--images NAME=PAGES_DIR]

TRUTH_DIR holds `<id>.json` (`lines` with `quad`); OUT_DIR is what the C# bench writes with `--scantrace 1 --drops 1`: `<id>.json`
(final lines), `<id>.drops.tsv` (words the noise rules removed) and `scan.tsv` (per page: the main detector's line count, each candidate
window, each line the window read produced (`wfound`), each line the page and tile scan kept (`kept`)).

A truth line is "found" when a final line with text overlaps it at IoU >= 0.5. Every other line gets the first cause that applies:

  cut_or_merged      a final line overlaps it (IoU >= 0.2, or holds >= 80% of it) but not well enough: wrong extent, joined, or split
  dropped_by_rule    a word the noise rules removed matches it at IoU >= 0.5
  scan_over_cap      the page scan kept more lines than its cap and discarded them all, this readout's detection among them
  lost_after_detect  a line the refiner produced (window read or scan) matches it at IoU >= 0.5, yet no final line does: an empty reading,
                     a line replaced or merged away
  window_no_lines    a candidate window holds its centre but the read of that window produced no line near it
  no_window          no candidate window holds its centre and no refiner line matches it, on a page the scan ran on
  scan_gated_off     the same, on a page where the scan's gate (few main-detector lines) kept the refiner from running at all

Truth boxes of some sets cover a whole display rather than one readout line (dataset boxes); the area split shows them apart.
Each truth line also gets scale (height as a share of the page's long side), turn (tall box: quarter turn) and, with --images, contrast
(5th-to-95th percentile gray range inside the box), so the table can say which kinds of readout go missing.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def box(q: list) -> list[float]:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]


def area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a: list[float], b: list[float]) -> float:
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def iou(a: list[float], b: list[float]) -> float:
    i = inter(a, b)
    return i / max(1e-9, area(a) + area(b) - i)


def read_scan(path: Path) -> dict[str, dict]:
    # A page is read again after each turn or angle the engine tries; only the first reading's trace is used, since later ones are in other
    # coordinates.
    pages: dict[str, dict] = defaultdict(lambda: {"windows": [], "wfound": [], "kept": [], "grid": 0, "blocks": 0})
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
            coords = kind.split()[1].split(",")
            pages[pid]["windows"].append([float(c) for c in coords])
        elif kind == "page":
            pages[pid]["grid"] = int(parts[8])
        elif kind == "wfound":
            pages[pid]["wfound"].append([float(x) for x in parts[2:6]])
        elif kind == "kept":
            pages[pid]["kept"].append([float(x) for x in parts[2:6]])
    return pages


def read_drops(path: Path) -> list[list[float]]:
    if not path.exists():
        return []
    out = []
    for raw in path.read_text().splitlines():
        p = raw.split("\t")
        if len(p) >= 5:
            out.append([float(x) for x in p[1:5]])
    return out


def contrast(images: Path | None, pid: str, b: list[float]) -> float | None:
    if images is None:
        return None
    from PIL import Image

    for ext in (".jpg", ".jpeg", ".png"):
        f = images / (pid + ext)
        if f.exists():
            im = Image.open(f).convert("L")
            crop = im.crop(tuple(int(round(v)) for v in b))
            vals = sorted(crop.getdata())
            if not vals:
                return None
            return float(vals[int(0.95 * (len(vals) - 1))] - vals[int(0.05 * (len(vals) - 1))])
    return None


def classify(t: list[float], final: list[list[float]], scan: dict, drops: list[list[float]]) -> str:
    if any(iou(t, f) >= 0.5 for f in final):
        return "found"
    at = max(1e-9, area(t))
    for f in final:
        if iou(t, f) >= 0.2 or inter(t, f) / at >= 0.8:
            return "cut_or_merged"
    if any(iou(t, b) >= 0.5 for b in drops):
        return "dropped_by_rule"
    if any(iou(t, b) >= 0.5 for b in scan["kept"]) and len(scan["kept"]) > 16:
        return "scan_over_cap"  # the page scan keeps at most 16 lines and discards all of them beyond that
    if any(iou(t, b) >= 0.5 for b in scan["wfound"] + scan["kept"]):
        return "lost_after_detect"  # detected by the refiner, absent from the output: empty reading, replaced or merged away
    cx, cy = (t[0] + t[2]) / 2, (t[1] + t[3]) / 2
    for w in scan["windows"]:
        if w[0] <= cx <= w[2] and w[1] <= cy <= w[3]:
            return "window_no_lines"
    # the engine scans a page only when the main detector finds few lines (<= 60, at most 2 wide and 2 tall ones): on a page with many lines
    # the scan never runs, so the refiner never sees the readout
    return "no_window" if scan["grid"] else "scan_gated_off"


def bucket(v: float, edges: list[float], names: list[str]) -> str:
    for e, n in zip(edges, names, strict=False):
        if v < e:
            return n
    return names[-1]


def run_set(truth: Path, out: Path, images: Path | None) -> dict:
    scans = read_scan(out / "scan.tsv")
    causes: Counter = Counter()
    by_scale: dict[str, Counter] = defaultdict(Counter)
    by_turn: dict[str, Counter] = defaultdict(Counter)
    by_contrast: dict[str, Counter] = defaultdict(Counter)
    by_area: dict[str, Counter] = defaultdict(Counter)
    for tp in sorted(truth.glob("*.json")):
        pid = tp.stem
        tr = json.loads(tp.read_text())
        w, h = tr.get("size", [1, 1])
        hp = out / (pid + ".json")
        final = []
        if hp.exists():
            for line in json.loads(hp.read_text()).get("lines", []):
                if line.get("box") and (line.get("text") or "").strip():
                    final.append(line["box"])
        drops = read_drops(out / (pid + ".drops.tsv"))
        scan = scans.get(pid, {"windows": [], "wfound": [], "kept": [], "grid": 0})
        for line in tr["lines"]:
            t = box(line["quad"])
            c = classify(t, final, scan, drops)
            causes[c] += 1
            height = min(t[2] - t[0], t[3] - t[1])  # the short side is the glyph height for upright and turned lines alike
            frac = height / max(w, h)
            by_scale[bucket(frac, [0.02, 0.04, 0.08], ["<2%", "2-4%", "4-8%", ">=8%"])][c] += 1
            share = area(t) / max(1.0, float(w) * h)
            by_area[bucket(share, [0.02, 0.1, 0.25], ["<2%", "2-10%", "10-25%", ">=25% (window-sized)"])][c] += 1
            by_turn["tall" if (t[3] - t[1]) > 1.2 * (t[2] - t[0]) else "wide"][c] += 1
            ct = contrast(images, pid, t)
            if ct is not None:
                by_contrast[bucket(ct, [40, 80, 140], ["<40", "40-80", "80-140", ">=140"])][c] += 1
    return {"causes": dict(causes), "scale": {k: dict(v) for k, v in by_scale.items()},
            "turn": {k: dict(v) for k, v in by_turn.items()}, "contrast": {k: dict(v) for k, v in by_contrast.items()},
            "area": {k: dict(v) for k, v in by_area.items()}}


ORDER = [
    "found", "cut_or_merged", "dropped_by_rule", "scan_over_cap", "lost_after_detect", "window_no_lines", "no_window", "scan_gated_off",
]


def table(title: str, rows: dict[str, dict]) -> str:
    lines = [f"{title:<24}" + "".join(f"{c:>19}" for c in ORDER) + f"{'n':>7}"]
    for name, r in rows.items():
        n = sum(r.get(c, 0) for c in ORDER)
        cells = "".join(f"{r.get(c, 0):>12} ({100 * r.get(c, 0) / max(1, n):4.1f}%)" for c in ORDER)
        lines.append(f"{name:<24}{cells}{n:>7}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="NAME=TRUTH_DIR:OUT_DIR")
    ap.add_argument("--images", action="append", default=[], help="NAME=PAGES_DIR (adds the contrast split)")
    ap.add_argument("--json")
    a = ap.parse_args()
    imgs = {k: Path(v) for k, v in (s.split("=", 1) for s in a.images)}
    res: dict[str, dict] = {}
    for s in a.set:
        name, rest = s.split("=", 1)
        t, o = rest.split(":", 1)
        res[name] = run_set(Path(t), Path(o), imgs.get(name))
    pooled: dict = {k: defaultdict(Counter) for k in ("scale", "turn", "contrast", "area")}
    pooled["causes"] = Counter()
    for r in res.values():
        pooled["causes"].update(r["causes"])
        for k in ("area", "scale", "turn", "contrast"):
            for b, c in r[k].items():
                pooled[k][b].update(c)
    print(table("set", {**{n: r["causes"] for n, r in res.items()}, "POOLED": dict(pooled["causes"])}))
    for k in ("area", "scale", "turn", "contrast"):
        print()
        print(table(f"pooled by {k}", {b: dict(c) for b, c in sorted(pooled[k].items())}))
    if a.json:
        flat = {k: (dict(v) if k == "causes" else {b: dict(c) for b, c in v.items()}) for k, v in pooled.items()}
        Path(a.json).write_text(json.dumps({"sets": res, "pooled": flat}, indent=1))


if __name__ == "__main__":
    main()
