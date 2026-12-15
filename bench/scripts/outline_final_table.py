"""Final outline table: every real set, per set and pooled, for each pipeline and Vision.

usage: OUTLINE_RAW_ROOT=DIR OUTLINE_V1_IDS=FILE outline_final_table.py RESULTS_DIR OUT.md
RESULTS_DIR/<pipeline>/<set>/<id>.json are the bench's per-picture outputs (ranker answer with its probability as "confidence"; with --probe also
"model_quad", "model_conf", "present"). Vision is re-scored from its raw outputs the same way (best_errors, worst corner as a share of the diagonal).
Thresholds are tuned on v2 + v3 + v4 only (the tuning pool); v5 is reported untuned.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oneocr_bench.outline_score import best_errors  # noqa: E402

# ROOT holds the earlier per-picture dumps and Vision outputs in the layout below; V1_IDS lists the ids of v1 (a subset of v2), one per line.
S = Path(os.environ["OUTLINE_RAW_ROOT"])
# Layout under OUTLINE_RAW_ROOT: index-vN.json (the set's index: id, width, height, corners or null, kind, source, classes) and vision-vN/ (Vision's raw
# per-picture outputs, one json each with quad and confidence).
INDEX = {k: S / f"index-{k}.json" for k in ("v2", "v3", "v4", "v5")}
V1_IDS = set(Path(os.environ["OUTLINE_V1_IDS"]).read_text().split())
VISION = {k: [S / f"vision-{k}"] for k in ("v2", "v3", "v4", "v5")}
TUNE = ("v2", "v3", "v4")
STRICT_FALSE, PERMISSIVE_FALSE = 1, 12  # false outlines allowed on the 154 no-document pictures of v2+v3+v4, as ced7108's Strict and Permissive have
CED = {"strict": 0.84027, "permissive": 0.0408}  # ced7108's frozen thresholds


def load_dir(d):
    return {p.stem: json.loads(p.read_text()) for p in Path(d).glob("*.json") if p.stem != "timing"}


def recs():
    out = []
    for k, f in INDEX.items():
        for r in json.load(open(f)):
            r = dict(r)
            r["set"] = k
            out.append(r)
    return out


RECS = recs()
MUSEUM = ("museumsvictoria", "smithsonian")


def subsets():
    pool = RECS
    d = {}
    for k in ("v1", "v2", "v3", "v4", "v5"):
        d[k] = [r for r in pool if (r["set"] == k) or (k == "v1" and r["set"] == "v2" and r["id"] in V1_IDS)]
    d["pooled v2-v5"] = pool
    d["tuning pool v2-v4"] = [r for r in pool if r["set"] in TUNE]
    return d


SUBS = subsets()
ROWS = {
    "all": lambda r: True,
    "pale": lambda r: "pale" in r.get("classes", []),
    "blank": lambda r: r.get("kind") == "blank",
    "museum": lambda r: str(r.get("source", "")).startswith(MUSEUM),
}


def get(run, r):
    return run[r["set"]].get(r["id"])


def accepted(d, thr, key="confidence", quad="quad", gate=None):
    if not d or not d.get(quad):
        return None
    if d.get(key, 1.0) < thr:
        return None
    if gate is not None and d.get("present", 0) < gate:
        return None
    return d[quad]


def row(sel, run, fn):
    docs = [r for r in sel if r["corners"]]
    nod = [r for r in sel if not r["corners"]]
    s1 = s2 = s5 = 0
    meds = []
    for r in docs:
        q = fn(get(run, r))
        if q:
            w = max(best_errors(r["corners"], q)) / math.hypot(r["width"], r["height"])
            meds.append(w)
            s1 += w <= 0.01
            s2 += w <= 0.02
            s5 += w <= 0.05
    f = sum(1 for r in nod if fn(get(run, r)))
    meds.sort()
    med = meds[len(meds) // 2] * 100 if meds else float("nan")
    n = len(docs)
    return n, s1, s2, s5, med, f, len(nod)


def fmt(t):
    n, s1, s2, s5, med, f, nn = t
    if n == 0 and nn == 0:
        return "-"
    p = lambda x: f"{100 * x / n:.1f}" if n else "-"
    fs = f"{f}/{nn}" if nn else "-"
    return f"{p(s2)} / {p(s1)} / {p(s5)} / {med:.2f} / {fs}" + f" (n={n})"


def tune_threshold(run, key, quad, allowed, gate_fn=None):
    """Lowest threshold (from the values seen) with at most `allowed` false outlines on the tuning pool's no-document pictures."""
    nod = [r for r in SUBS["tuning pool v2-v4"] if not r["corners"]]
    vals = sorted({(get(run, r) or {}).get(key, 0) for r in nod if (get(run, r) or {}).get(quad)}, reverse=True)
    # false(t) = number of no-doc pictures with a quad and value >= t; choose the smallest t with false <= allowed
    ds = sorted([(get(run, r) or {}).get(key, 0) for r in nod if (get(run, r) or {}).get(quad)], reverse=True)
    if len(ds) <= allowed:
        return 0.0001
    # the (allowed+1)-th highest value must be excluded: threshold just above it
    return math.nextafter(ds[allowed], 2)


def main():
    res, outp = Path(sys.argv[1]), Path(sys.argv[2])
    pipes = sorted(p.name for p in res.iterdir() if p.is_dir())
    runs = {p: {s: load_dir(res / p / s) for s in ("v2", "v3", "v4", "v5")} for p in pipes}
    vis = {}
    for s, dirs in VISION.items():
        vis[s] = {}
        for d in dirs:
            if Path(d).exists():
                vis[s].update(load_dir(d))
    cols = []  # (name, run, fn)
    notes = []
    for p in pipes:
        run = runs[p]
        if p == "A":
            for m, t in CED.items():
                cols.append((f"ced7108 {m} (thr {t})", run, lambda d, t=t: accepted(d, t)))
            for m, a in (("strict", STRICT_FALSE), ("permissive", PERMISSIVE_FALSE)):
                t = tune_threshold(run, "confidence", "quad", a)
                notes.append(f"A re-derived {m}-style threshold {t:.5f} (false<={a} on v2+v3+v4 no-doc)")
            continue
        for m, a in (("strict-style", STRICT_FALSE), ("permissive-style", PERMISSIVE_FALSE)):
            t = tune_threshold(run, "confidence", "quad", a)
            notes.append(f"{p} ranker {m} threshold {t:.5f}")
            cols.append((f"{p} ranker {m}", run, lambda d, t=t: accepted(d, t)))
        if p.endswith("1"):
            for m, a in (("strict-style", STRICT_FALSE), ("permissive-style", PERMISSIVE_FALSE)):
                t = tune_threshold(run, "present", "model_quad", a)
                notes.append(f"{p} model alone, presence {m} threshold {t:.6f}")
                cols.append((f"{p} model alone, presence {m}", run, lambda d, t=t: accepted(d, t, "present", "model_quad")))
    cols.append(("Vision conf 0.3", {s: vis[s] for s in vis}, lambda d: accepted(d, 0.3)))
    cols.append(("Vision conf 0", {s: vis[s] for s in vis}, lambda d: accepted(d, 0.0)))
    lines = ["# Outline finder, final table", "", "Cells: s2 / s1 / s5 (% of documents, worst corner within 2 / 1 / 5% of the diagonal) / median worst corner (% of diagonal, over found) / false outlines on no-document pictures. n = documents.", ""]
    lines += ["Thresholds were tuned on v2 + v3 + v4 only (strict-style: at most 1 false outline of the 154 no-document pictures there; permissive-style: at most 12, as ced7108's Strict and Permissive give). v5 is untuned. ced7108's own constants are its frozen ones.", ""]
    lines += ["Tuned thresholds:", ""] + [f"- {n}" for n in notes] + [""]
    for sname, sel in SUBS.items():
        for rname, rf in ROWS.items():
            sub = [r for r in sel if rf(r)]
            if not sub:
                continue
            lines.append(f"## {sname} / {rname} ({sum(1 for r in sub if r['corners'])} documents, {sum(1 for r in sub if not r['corners'])} without)")
            lines.append("")
            lines.append("| column | s2 / s1 / s5 / median / false |")
            lines.append("|---|---|")
            for name, run, fn in cols:
                lines.append(f"| {name} | {fmt(row(sub, run, fn))} |")
            lines.append("")
    outp.write_text("\n".join(lines) + "\n")
    print("\n".join(notes))


if __name__ == "__main__":
    main()
