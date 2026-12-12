"""Baseline table and cause table for the real device-photo display set.

    python -m oneocr_bench.seg7_real_table --truth SET_DIR --engine NAME=HYP_DIR [--engine ...] [--cause NAME] [--json OUT]

HYP_DIR holds `<id>.json` per page. Our own bench writes `lines` with boxes; black-box engines write `lines` (Tesseract) or only `words`
(PaddleOCR, docTR, Vision): where a page has no `lines`, each word is taken as a line, the same rule for every engine that lacks them. Scoring is
`seg7_page_score.score_page` (values found anywhere on the page, exact line, order-free line CER, detection recall at IoU 0.5, extra lines per
panel), pooled per source and per device class. `--cause NAME` adds the table of what went wrong for that engine on every truth line that was
not found: not detected, split over several lines, misread (with the character differences), plus the junk lines that touch no truth line.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
from pathlib import Path

from .seg7_page_score import iou, norm, pool, score_page

CLASS = {"thermometer": "thermometer", "energy meter": "energy meter", "electricity meter": "energy meter", "glucose meter": "medical", "pulse oximeter": "medical",
         "patient monitor": "medical", "multimeter": "bench instrument", "power supply tester": "bench instrument", "caliper": "bench instrument",
         "clock radio": "clock/watch", "led watch": "clock/watch", "watch": "clock/watch", "kitchen scale": "scale", "calculator": "calculator",
         "barometer": "weather", "clock": "clock/watch", "blood pressure monitor": "medical", "frequency counter": "bench instrument", "thermostat": "weather", "weather station": "weather", "scoreboard": "sign/scoreboard"}  # fmt: skip


def hyp_lines(path: Path) -> dict:
    if not path.exists():
        return {"lines": []}
    d = json.loads(path.read_text())
    lines = d.get("lines")
    if lines is None:
        lines = [{"text": w["text"], "box": w.get("box")} for w in d.get("words", [])]
    return {"lines": lines}


def box_of(q: list) -> list[float]:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]


def overlap_frac(t: list[float], h: list[float]) -> float:
    ix = max(0.0, min(t[2], h[2]) - max(t[0], h[0]))
    iy = max(0.0, min(t[3], h[3]) - max(t[1], h[1]))
    ta = (t[2] - t[0]) * (t[3] - t[1])
    return ix * iy / ta if ta > 0 else 0.0


def causes(truths: list[dict], hyps: dict[str, dict]) -> dict:
    out = collections.Counter()
    ops = collections.Counter()
    junk = collections.Counter()
    junk_n = 0
    lines_n = 0
    for tr in truths:
        hy = hyps[tr["id"]]["lines"]
        hl = [(norm(h["text"]), h.get("box")) for h in hy if norm(h["text"])]
        page = "".join(t for t, _ in hl)
        touched: set[int] = set()
        for ln in tr["lines"]:
            lines_n += 1
            t, tb = norm(ln["text"]), box_of(ln["quad"])
            over = [(j, h, b) for j, (h, b) in enumerate(hl) if b is not None and overlap_frac(tb, b) >= 0.3]
            touched.update(j for j, _, _ in over)
            if t in page:
                out["found"] += 1
                continue
            if not over:
                out["not found (nothing read on it)"] += 1
                continue
            joined = "".join(h for _, h, _ in sorted(over, key=lambda o: o[2][0]))
            if t in joined or difflib.SequenceMatcher(None, t, joined).ratio() >= 0.999:
                out["split over several lines"] += 1
                continue
            best = max(over, key=lambda o: difflib.SequenceMatcher(None, t, o[1]).ratio())[1]
            out["misread"] += 1
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, t, best).get_opcodes():
                if tag != "equal":
                    ops[f"{tag}: '{t[i1:i2]}' -> '{best[j1:j2]}'"] += 1
        for j, (h, b) in enumerate(hl):
            if j not in touched:
                junk_n += 1
                junk[h] += 1
    return {"truth_lines": lines_n, "by_cause": dict(out), "junk_lines": junk_n, "junk_per_panel": round(junk_n / max(1, len(truths)), 2),
            "top_misread_edits": ops.most_common(15), "top_junk": junk.most_common(12)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--engine", action="append", required=True)
    ap.add_argument("--cause")
    ap.add_argument("--json")
    a = ap.parse_args()
    td = Path(a.truth)
    truths = [json.loads(p.read_text()) for p in sorted((td / "truth").glob("*.json"))]
    meta = {m: v for m, v in json.loads((td / "manifest.json").read_text()).items()} if (td / "manifest.json").exists() else {}
    engines = dict(e.split("=", 1) for e in a.engine)
    report: dict = {}
    for name, d in engines.items():
        hyps = {t["id"]: hyp_lines(Path(d) / f"{t['id']}.json") for t in truths}
        groups: dict[str, list] = collections.defaultdict(list)
        for t in truths:
            r = score_page(t, hyps[t["id"]])
            m = meta.get(t["id"], {})
            groups["all"].append(r)
            groups["source:" + t.get("source", m.get("source", "?"))].append(r)
            groups["class:" + CLASS.get(t.get("device", ""), t.get("device", "?"))].append(r)
        report[name] = {k: pool(v) for k, v in sorted(groups.items())}
        if a.cause == name:
            report["causes:" + name] = causes(truths, hyps)
    for name in engines:
        print(f"{name:28s}", {k: report[name]["all"].get(k) for k in ("panels", "lines", "value_found", "exact_line", "cer", "det_recall_iou50", "extra_lines_per_panel")})
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
