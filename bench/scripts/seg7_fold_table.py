"""Scores page readings of the fold roots (seg7_fold_roots.py) per source, pooled and on the eval photos.

    python bench/scripts/seg7_fold_table.py --fold-roots DIR --eval-truth SEG7_REAL_EVAL_V2 --hyp NAME=DIR [--hyp NAME=DIR ...] [--merge-eval OUT]

DIR holds `f<N>/<set>/<id>.json` as `seg7_fold_read.sh` writes them. For each form: one row per source (the set name before `__`), the pool, and the eval
photos (sets ending `__eval`), each with detection recall at IoU 0.5, extra lines per photo, exact lines and line CER on the sources that carry truth text.
With --merge-eval the eval photos' readings of every fold are copied into one directory per form (OUT/NAME/<id>.json) and scored with the page scorer the
real-photo table uses (values found, line CER, detection recall).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg7_dev_recall import fmt, score_set  # noqa: E402


def add(into: dict, t: dict) -> None:
    for k, v in t.items():
        into[k] = into.get(k, 0) + v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-roots", required=True)
    ap.add_argument("--eval-truth", required=True)
    ap.add_argument("--hyp", action="append", required=True)
    ap.add_argument("--merge-eval")
    ap.add_argument("--json")
    ap.add_argument("--sets-re", default=".")
    a = ap.parse_args()
    roots = Path(a.fold_roots)
    folds = sorted(p.name for p in roots.iterdir() if p.is_dir() and p.name.startswith("f"))
    allj: dict = {}
    for spec in a.hyp:
        name, d = spec.split("=", 1)
        per: dict[str, dict] = {}
        pool: dict = {}
        ev: dict = {}
        for f in folds:
            for sd in sorted(p for p in (roots / f).iterdir() if p.is_dir() and re.search(a.sets_re, p.name)):
                t = score_set(sd / "truth", Path(d) / f / sd.name)
                add(per.setdefault(sd.name.split("__")[0], {}), t)
                add(pool, t)
                if sd.name.endswith("__eval"):
                    add(ev, t)
                    if a.merge_eval:
                        out = Path(a.merge_eval) / name
                        out.mkdir(parents=True, exist_ok=True)
                        for h in (Path(d) / f / sd.name).glob("*.json"):
                            shutil.copy2(h, out / h.name)
        print(f"## {name}")
        for g, t in sorted(per.items()):
            print(fmt(g, t))
        print(fmt("POOL", pool))
        print(fmt("EVAL-v2 photos", ev))
        allj[name] = {"sources": per, "pool": pool, "eval": ev}
        if a.merge_eval:
            r = subprocess.run([sys.executable, "-m", "oneocr_bench.seg7_real_table", "--truth", a.eval_truth, "--engine", f"{name}={Path(a.merge_eval) / name}"], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
            print("bar scorer (eval-v2):")
            print("\n".join((r.stdout or r.stderr).strip().splitlines()[-12:]))
    if a.json:
        Path(a.json).write_text(json.dumps(allj, indent=1))


if __name__ == "__main__":
    main()
