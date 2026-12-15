# ruff: noqa: E501
"""Side-by-side of ranker tables and slice rows from `train.docrank table` / `train.docrank_slices` JSON files.

Usage: uv run python -m train.docrank_compare NAME=table.json ... -- NAME=slices.json ...
"""
import json
import sys
from pathlib import Path

a = sys.argv[1:]
i = a.index("--")
for spec in a[:i]:
    n, p = spec.split("=")
    r = json.loads(Path(p).read_text())
    for fp in ("fp1", "fp2"):
        print(f"{n:16s} {fp} s1/s2/s5 {r[fp]['s1']:.1f}/{r[fp]['s2']:.1f}/{r[fp]['s5']:.1f} false {r[fp]['false']} thr {r[fp]['threshold']:.4f}  ceiling s2 {r['ceiling']['s2']:.1f}")
sl = {s.split("=")[0]: json.loads(Path(s.split("=")[1]).read_text()) for s in a[i + 1 :]}
keys = sorted(next(iter(sl.values()))["fp2"]["rows"])
for fp in ("fp2",):
    print(fp, "accepted % (ceil %)  " + "  ".join(f"{n:>16s}" for n in sl))
    for k in keys:
        if k.split("|")[1].startswith("src:") and not k.startswith("rf4"):
            continue
        row = [sl[n][fp]["rows"].get(k) for n in sl]
        if row[0]["n"] < 8 or "partly-hidden" in k:
            continue
        print(f"{k:55s} n={row[0]['n']:4d} " + "  ".join(f"{r['accepted']:5.1f} ({r['ceil']:4.1f})" if r else "      -" for r in row))
