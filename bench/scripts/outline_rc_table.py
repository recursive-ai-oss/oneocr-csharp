"""Table of the shipped document search: the library's own Strict and Permissive answers per real-photo set, next to Vision.

usage: OUTLINE_RAW_ROOT=DIR OUTLINE_V1_IDS=FILE outline_rc_table.py RESULTS_DIR OUT.md
RESULTS_DIR/<mode>/<set>/<id>.json are the bench's per-picture outputs of `rectify outline --rmode strict|permissive` with the models of the package
(no files passed), where a null quad means the library returned no outline. Scoring is that of outline_final_table.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import outline_final_table as T


def main():
    res, outp = Path(sys.argv[1]), Path(sys.argv[2])
    modes = [m for m in ("strict", "permissive") if (res / m).is_dir()]
    runs = {m: {s: T.load_dir(res / m / s) for s in ("v2", "v3", "v4", "v5")} for m in modes}
    vis = {s: T.load_dir(d[0]) for s, d in T.VISION.items()}
    cols = [(f"shipped {m}", runs[m], lambda d: T.accepted(d, 0.0)) for m in modes]
    cols += [("Vision conf 0.3", vis, lambda d: T.accepted(d, 0.3)), ("Vision conf 0", vis, lambda d: T.accepted(d, 0.0))]
    lines = ["Cells: s2 / s1 / s5 (% of documents, worst corner within 2 / 1 / 5% of the diagonal) / median worst corner (% of diagonal, over found) / false outlines on no-document pictures. n = documents.", ""]
    for sname, sel in T.SUBS.items():
        for rname, rf in T.ROWS.items():
            sub = [r for r in sel if rf(r)]
            if not sub:
                continue
            lines += [f"### {sname} / {rname} ({sum(1 for r in sub if r['corners'])} documents, {sum(1 for r in sub if not r['corners'])} without)", "", "| column | s2 / s1 / s5 / median / false |", "|---|---|"]
            lines += [f"| {name} | {T.fmt(T.row(sub, run, fn))} |" for name, run, fn in cols]
            lines.append("")
    outp.write_text("\n".join(lines) + "\n")
    for m in modes:
        for s in ("v2", "v3", "v4", "v5"):
            t = json.loads((res / m / s / "timing.json").read_text()) if (res / m / s / "timing.json").exists() else {}
            print(m, s, t)


if __name__ == "__main__":
    main()
