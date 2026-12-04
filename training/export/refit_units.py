"""Refits the Han and kana confidence curves of a family container on page units and rewrites the container's `calibration` member.

The page stage emits one unit per line for scripts written without spaces, so the curve must map the confidence of those units, not of
line-crop words. Input: JSONL files of units {text, raw, exact} from the calibration split read through the full page stage (horizontal and
vertical files alike). Only the calibration split is fitted; ECE is reported on a split-half of the same units (by page hash), 15 bins.
Weights and every other manifest member are kept; only `calibration.scripts` for the refitted scripts changes. Units from vertical
pages (a set name ending in `vertical` or `vcalib`) fit `<Script>:vertical` curves, which vertical lines use in place of `<Script>`.

    uv run python -m export.refit_units IN.onm OUT.onm --units a.jsonl b.jsonl ... [--version 0.1.2] [--report r.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from data.families_ms import dominant_script
from eval.calibrate import apply_map, ece, fit_map
from export.add_report_calibration import MAGIC, _pad, _split


def load(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        name = Path(p).stem
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            if ln:
                r = json.loads(ln)
                r["set"] = name
                vertical = name.endswith(("vertical", "vcalib"))
                r["script"] = dominant_script(r["text"], "Hani") + (":vertical" if vertical else "")
                rows.append(r)
    return rows


def fit(rows: list[dict], scripts: set[str], min_units: int = 100) -> dict:
    curves = {}
    for s in sorted(scripts) + sorted(f"{s}:vertical" for s in scripts):
        v = [r for r in rows if r["script"] == s]
        if len(v) >= min_units:
            curves[s] = fit_map(np.array([r["raw"] for r in v]), np.array([r["exact"] for r in v], dtype=float))
    for suffix in ("", ":vertical"):
        if "Kana" + suffix in curves and "Hira" + suffix not in curves and "Hira" in scripts:  # too few Hiragana-led units to fit alone: kana share one curve
            curves["Hira" + suffix] = curves["Kana" + suffix]
    return curves


def report(rows: list[dict], curves: dict) -> dict:
    out = {}
    for name in sorted({r["set"] for r in rows}) + ["all"]:
        g = [r for r in rows if name in ("all", r["set"])]
        if len(g) < 30:
            continue
        ok = np.array([r["exact"] for r in g], dtype=float)
        raw = np.array([r["raw"] for r in g])
        cal = np.array([apply_map(r["raw"], curves[r["script"]]) if r["script"] in curves else r["raw"] for r in g])
        out[name] = {"units": len(g), "accuracy": float(ok.mean()), "mean_raw": float(raw.mean()), "ece_raw": ece(raw, ok), "ece": ece(cal, ok)}
        if all("conf" in r for r in g):  # the curve the units were read with (the parent container's), for a before/after on the same units
            out[name]["ece_parent"] = ece(np.array([r["conf"] for r in g]), ok)
    return out


def by_kind(rows: list[dict], curves: dict) -> dict:
    """ECE per script and per kind (horizontal, vertical) on the same units, fitted curve beside the curve the units were read with."""
    out = {}
    for key in sorted({r["script"] for r in rows}):
        g = [r for r in rows if r["script"] == key]
        if len(g) < 30:
            continue
        ok = np.array([r["exact"] for r in g], dtype=float)
        cal = np.array([apply_map(r["raw"], curves[key]) if key in curves else r["raw"] for r in g])
        out[key] = {"units": len(g), "accuracy": float(ok.mean()), "ece": ece(cal, ok)}
        if all("conf" in r for r in g):
            out[key]["ece_parent"] = ece(np.array([r["conf"] for r in g]), ok)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--units", nargs="+", required=True)
    ap.add_argument("--version", default="0.1.2")
    ap.add_argument("--report")
    ap.add_argument("--scripts", default="Hani,Hira,Kana")
    ap.add_argument("--member", default="calibration", choices=["calibration", "report_calibration"],
                    help="report_calibration changes only the confidence a page reports, never its text (spec: model-container-v1)")
    a = ap.parse_args()
    rows = load(a.units)
    scripts = set(a.scripts.split(","))
    pages = sorted({(r["set"], r["page"]) for r in rows})
    # half the pages by hash (page index would line up with the generator's layout cycle): no page is in both halves
    held = {p for p in pages if int(hashlib.md5(f"{p[0]}/{p[1]}".encode()).hexdigest()[:8], 16) % 2 == 1}
    fit_rows = [r for r in rows if (r["set"], r["page"]) not in held]
    test_rows = [r for r in rows if (r["set"], r["page"]) in held]
    half = fit(fit_rows, scripts)
    rep = {"split_half": {"fit_pages": len(pages) - len(held), "held_pages": len(held), "held_out": report(test_rows, half)}}
    rep["split_half"]["held_out_by_script"] = by_kind(test_rows, half)
    curves = fit(rows, scripts)
    rep["full_fit_in_sample"] = report(rows, curves)
    fmt, manifest, body = _split(Path(a.src).read_bytes())
    target = manifest.setdefault(a.member, {"raw": manifest["calibration"]["raw"], "scripts": {}}) if a.member != "calibration" else manifest["calibration"]
    target["scripts"].update(curves)
    manifest["version"] = a.version
    new = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    out = bytearray(MAGIC + struct.pack("<II", fmt, len(new)) + new)
    out += bytes(_pad(len(out)))
    out += body
    Path(a.dst).write_bytes(bytes(out))
    rep["file"] = {"sha256": hashlib.sha256(bytes(out)).hexdigest(), "bytes": len(out), "curves": {s: len(c["x"]) for s, c in curves.items()}}
    print(json.dumps(rep, indent=1))
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
