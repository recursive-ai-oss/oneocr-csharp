"""Compares two version-1 containers: the tensor data region byte for byte, then every manifest member, and lists the members that differ.

Used to show that a container that only gained a `report_calibration` member (and a new version string) still carries the same weights and
the same `calibration` as its parent.

    uv run python -m export.compare_containers A.onm B.onm
"""

from __future__ import annotations

import sys
from pathlib import Path

from export.add_report_calibration import _split


def compare(a: Path, b: Path) -> dict:
    fa, ma, ba = _split(a.read_bytes())
    fb, mb, bb = _split(b.read_bytes())
    differing = sorted(k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k))
    return {
        "format": [fa, fb],
        "data_region_equal": ba == bb,
        "data_region_bytes": [len(ba), len(bb)],
        "members_differing": differing,
        "calibration_equal": ma.get("calibration") == mb.get("calibration"),
    }


if __name__ == "__main__":
    r = compare(Path(sys.argv[1]), Path(sys.argv[2]))
    for k, v in r.items():
        print(f"{k}: {v}")
