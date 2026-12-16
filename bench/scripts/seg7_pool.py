"""Builds the pool root of real display photos for `OneOcr.Bench ms` and scores it per source.

    python bench/scripts/seg7_pool.py build --out ROOT --dev1 DIR --dev2 DIR --eval DIR --yandex DIR
    python bench/scripts/seg7_pool.py score --root ROOT --hyp HYP_DIR [--json OUT] [--sets a,b]

`build` links every photo (hard links) of the real display sets into one root of set directories named `<source>__<origin>` (pages/ and truth/ of links), where
the source is the photo's dataset or uploader group (yuva, commons, datacluster, yandex, one per Roboflow or Kaggle set) and the origin the set it came from.
`score` prints, per source and pooled, detection recall at IoU 0.5, extra lines per photo, exact lines and line CER (bench/scripts/seg7_dev_recall.py's
scoring), plus the same rows for the origin `eval` alone.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg7_dev_recall import box, fmt, score_set  # noqa: E402
from oneocr_bench.seg7_page_score import iou, norm  # noqa: E402


GROUPS = {"yuva_eb": "yuva", "wikimedia_commons": "commons", "datacluster_thermometers": "datacluster"}


def link_set(root: Path, name: str, pages: Path, truth: Path, ids: set[str] | None) -> int:
    d = root / name
    (d / "pages").mkdir(parents=True, exist_ok=True)
    (d / "truth").mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(pages.iterdir()):
        if ids is not None and p.stem not in ids:
            continue
        t = truth / (p.stem + ".json")
        if not t.exists():
            continue
        for src, dst in ((p, d / "pages" / p.name), (t, d / "truth" / t.name)):
            if not dst.exists():
                # A hard link (the image reader refuses a symbolic link), a copy across file systems.
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
        n += 1
    return n


def build(a: argparse.Namespace) -> None:
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    for origin, d in (("dev1", Path(a.dev1)), ("eval", Path(a.eval))):
        manifest = json.loads((d / "manifest.json").read_text())
        for group in sorted({v["source"] for v in manifest.values()}):
            ids = {k for k, v in manifest.items() if v["source"] == group}
            print(f"{GROUPS.get(group, group)}__{origin}", link_set(root, f"{GROUPS.get(group, group)}__{origin}", d / "pages", d / "truth", ids))
    for d in sorted(p for p in Path(a.dev2).iterdir() if p.is_dir()):
        print(f"{d.name}__dev2", link_set(root, f"{d.name}__dev2", d / "images", d / "truth", None))
    y = Path(a.yandex)
    print("yandex__held2", link_set(root, "yandex__held2", y / "pages", y / "truth", None))


def breakdown(truth_dir: Path, hyp_dir: Path) -> dict[str, int]:
    """Where each truth line ends: read at IoU 0.5, box off (0.3-0.5), window but no line, or no window near it."""
    c = {"lines": 0, "found": 0, "box_off": 0, "window_no_line": 0, "no_window": 0}
    for tp in sorted(truth_dir.glob("*.json")):
        truth = json.loads(tp.read_text())
        hp = hyp_dir / tp.name
        hj = json.loads(hp.read_text()) if hp.exists() else {}
        hb = [l["box"] for l in hj.get("lines", []) if l.get("box") and norm(l.get("text") or "")]
        wins = hj.get("display_regions", [])
        for l in truth["lines"]:
            tb = box(l["quad"])
            c["lines"] += 1
            best = max((iou(tb, b) for b in hb), default=0.0)
            area = max(1e-9, (tb[2] - tb[0]) * (tb[3] - tb[1]))
            inwin = any(max(0, min(tb[2], w[2]) - max(tb[0], w[0])) * max(0, min(tb[3], w[3]) - max(tb[1], w[1])) / area >= 0.5 for w in wins)
            c["found" if best >= 0.5 else "box_off" if best >= 0.3 else "window_no_line" if inwin else "no_window"] += 1
    return c


def score(a: argparse.Namespace) -> None:
    root, hyp = Path(a.root), Path(a.hyp)
    sets = [s for s in sorted(p.name for p in root.iterdir() if p.is_dir()) if not a.sets or s in a.sets.split(",")]
    per: dict[str, dict] = {}
    rows: dict[str, dict] = {}
    for s in sets:
        t = score_set(root / s / "truth", hyp / s)
        rows[s] = t
        g = s.split("__")[0]
        agg = per.setdefault(g, {})
        for k, v in t.items():
            agg[k] = agg.get(k, 0) + v
    for g, t in per.items():
        print(fmt(g, t))
    tot: dict[str, int] = {}
    ev: dict[str, int] = {}
    for s, t in rows.items():
        for k, v in t.items():
            tot[k] = tot.get(k, 0) + v
            if s.endswith("__eval"):
                ev[k] = ev.get(k, 0) + v
    if a.breakdown:
        bd: dict[str, dict[str, int]] = {}
        for s in sets:
            g = s.split("__")[0] + (" [eval]" if s.endswith("__eval") else "")
            for k, v in breakdown(root / s / "truth", hyp / s).items():
                bd.setdefault(g, {}).setdefault(k, 0)
                bd[g][k] += v
        for g, c in sorted(bd.items()):
            n = max(1, c["lines"])
            print(f"miss {g:28s} lines {c['lines']:4d} found {100 * c['found'] / n:5.1f} box-off {100 * c['box_off'] / n:5.1f} window-no-line {100 * c['window_no_line'] / n:5.1f} no-window {100 * c['no_window'] / n:5.1f}")
    print(fmt("POOL", tot))
    if ev:
        print(fmt("EVAL-v2 (all sources)", ev))
    if a.json:
        Path(a.json).write_text(json.dumps({"sets": rows, "sources": per, "pool": tot, "eval": ev}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    for k in ("out", "dev1", "dev2", "eval", "yandex"):
        b.add_argument("--" + k, required=True)
    s = sub.add_parser("score")
    s.add_argument("--root", required=True)
    s.add_argument("--hyp", required=True)
    s.add_argument("--json")
    s.add_argument("--sets")
    s.add_argument("--breakdown", action="store_true")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else score(a)


if __name__ == "__main__":
    main()
