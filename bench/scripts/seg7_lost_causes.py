"""Round 10: for each truth readout the refiner detected (scan.tsv wfound/kept at IoU>=.5) that the final page has no text line for,
say where it was lost, from the per-page stage log (<id>.stages.tsv) and the angle trace (<id>.angles.txt).

  python r10_causes.py ROOTS_DIR OUT_DIR [--json F] [--list CLASS]

Classes (lost lines only):
  b_turned        the first reading held a text line there, and the page was replaced by a reading at another angle or quarter turn
  c_filtered      the first reading held a text line there, the page stayed on the first reading, and a rule dropped it (junk-drop entry)
  c_merged        the first reading read it, nothing dropped it by a rule, and it is not in the final page (merged, split, cut)
  a_empty_strip   a strip covers it in the first reading but the recognizer returned no word
  a_no_strip      the refiner's line reached no strip of the first reading
"""
import argparse
import json
import sys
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
    return "no_window"




def read_stages(p: Path):
    rows = []
    if not p.exists():
        return rows
    for raw in p.read_text().splitlines():
        f = raw.split("\t")
        if len(f) < 7:
            continue
        rows.append((f[0], int(f[1]), [float(x) for x in f[2:6]], float(f[6]), f[7] if len(f) > 7 else ""))
    return rows


def covers(t, b, thr=0.5):
    return iou(t, b) >= thr or inter(t, b) / max(1e-9, area(t)) >= 0.8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots")
    ap.add_argument("out")
    ap.add_argument("--json")
    ap.add_argument("--list")
    a = ap.parse_args()
    roots, out = Path(a.roots), Path(a.out)
    tot = defaultdict(Counter)
    listing = []
    for sd in sorted(roots.iterdir()):
        name = sd.name
        od = out / name
        if not od.exists():
            continue
        scans = read_scan(od / "scan.tsv")
        for tp in sorted((sd / "truth").glob("*.json")):
            pid = tp.stem
            tr = json.loads(tp.read_text())
            hp = od / (pid + ".json")
            final = [l["box"] for l in json.loads(hp.read_text()).get("lines", []) if l.get("box") and (l.get("text") or "").strip()] if hp.exists() else []
            drops = read_drops(od / (pid + ".drops.tsv"))
            scan = scans.get(pid, {"windows": [], "wfound": [], "kept": [], "grid": 0})
            st = read_stages(od / (pid + ".stages.tsv"))
            ang = (od / (pid + ".angles.txt")).read_text().splitlines() if (od / (pid + ".angles.txt")).exists() else []
            r0 = min((r for _, r, *_ in st), default=0)
            first_reads = [(b, c, tx) for s, r, b, c, tx in st if r == r0 and s in ("read", "sign-reread") and tx.strip()]
            later_reads = [(b, c, tx) for s, r, b, c, tx in st if r != r0 and s in ("read", "sign-reread") and tx.strip()]
            first_strips = [b for s, r, b, c, tx in st if r == r0 and s.startswith("strip")]
            first_junk = [(b, tx) for s, r, b, c, tx in st if r == r0 and s.startswith("junk-drop")]
            searched = any(l.startswith(("quarter", "first")) or l[:1] in "+-0123456789" and not l.startswith(("weak", "first")) for l in ang)
            # which reading the final page came from: count final lines that match a first-reading word vs a later one
            in_first = sum(any(iou(f, b) >= 0.5 for b, _, _ in first_reads) for f in final)
            in_later = sum(any(iou(f, b) >= 0.5 for b, _, _ in later_reads) for f in final)
            replaced = bool(later_reads) and in_later > in_first
            for line in tr["lines"]:
                t = box(line["quad"])
                c = classify(t, final, scan, drops)
                if c == "found":
                    tot[name]["found"] += 1
                    continue
                if c != "lost_after_detect":
                    tot[name]["other"] += 1
                    continue
                if any(covers(t, b) for b, _, _ in first_reads):
                    if replaced:
                        k = "b_turned"
                    elif any(covers(t, b) for b, _ in first_junk):
                        k = "c_filtered"
                    else:
                        k = "c_merged"
                elif any(covers(t, b) for b in first_strips):
                    k = "a_empty_strip" if not replaced else "b_turned_empty"
                else:
                    k = "a_no_strip" if not replaced else "b_turned_nostrip"
                tot[name][k] += 1
                listing.append((k, name, pid, [round(x) for x in t], ang[-4:] if ang else []))
    keys = ["found", "other", "b_turned", "b_turned_empty", "b_turned_nostrip", "c_filtered", "c_merged", "a_empty_strip", "a_no_strip"]
    print("set".ljust(26) + "".join(k.rjust(17) for k in keys))
    pooled = Counter()
    for n, c in tot.items():
        pooled.update(c)
        print(n.ljust(26) + "".join(str(c.get(k, 0)).rjust(17) for k in keys))
    print("POOLED".ljust(26) + "".join(str(pooled.get(k, 0)).rjust(17) for k in keys))
    if a.list:
        for k, name, pid, t, ang in listing:
            if k == a.list:
                print(k, name, pid, t, ang)
    if a.json:
        Path(a.json).write_text(json.dumps({"sets": {n: dict(c) for n, c in tot.items()}, "pooled": dict(pooled), "list": listing}))


main()
