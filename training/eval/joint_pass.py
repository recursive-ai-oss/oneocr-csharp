"""Which candidates keep every document set within noise of the starting model, and how the passing ones rank on the display dev crops.

    uv run python -m eval.joint_pass TABLE.json --base NAME [--rank-set SET]

TABLE.json is eval.joint_table's --out. Noise rule: a candidate's CER on each document set is no worse than the base's by more than
max(0.05 pp absolute, 5 % relative). Document sets: val, web, gaps, ui, tight, mask, qty, figures, shot, phone, cord_dev, gen_dev.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DOC_SETS = ["val", "web", "gaps", "ui", "tight", "mask", "qty", "figures", "shot", "phone", "cord_dev", "gen_dev"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--base", required=True)
    ap.add_argument("--rank-set", default="dev2")
    a = ap.parse_args()
    t = json.loads(Path(a.table).read_text())
    names = [n for n in next(iter(t.values())) if n != a.base]
    rows = []
    for n in names:
        bad = []
        for s in DOC_SETS:
            b, c = t[s][a.base]["cer"], t[s][n]["cer"]
            if c > b + max(0.05, 0.05 * b):
                bad.append(f"{s} {b:.2f}->{c:.2f}")
        rows.append((n, bad, t[a.rank_set][n]["cer"]))
    for n, bad, r in sorted(rows, key=lambda x: (bool(x[1]), x[2])):
        print(f"{n}: {'PASS' if not bad else 'fails ' + ', '.join(bad)}; {a.rank_set} CER {r:.2f}")


if __name__ == "__main__":
    main()
