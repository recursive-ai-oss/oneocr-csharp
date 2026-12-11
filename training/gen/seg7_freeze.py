"""Freezes a display set root: writes `truth/<id>.txt` next to every `truth/<id>.json` (the shown values, whitespace-separated, in line order,
the file contract of oneocr_bench.seg7_score), a SHA256SUMS over pages and truth, and makes the tree read-only.

    uv run python -m gen.seg7_freeze ROOT
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from pathlib import Path


def main() -> None:
    root = Path(sys.argv[1])
    for tj in sorted(root.glob("*/truth/*.json")):
        t = json.loads(tj.read_text(encoding="utf-8"))
        tj.with_suffix(".txt").write_text(" ".join(ln["text"] for ln in t["lines"]) + "\n", encoding="utf-8")
    sums = []
    for p in sorted(root.glob("*/pages/*")) + sorted(root.glob("*/truth/*")):
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}")
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    digest = hashlib.sha256(("\n".join(sums) + "\n").encode()).hexdigest()
    for dirpath, dirs, files in os.walk(root):
        for n in files + dirs:
            p = Path(dirpath) / n
            p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print(f"{len(sums)} files, digest {digest}")


if __name__ == "__main__":
    main()
