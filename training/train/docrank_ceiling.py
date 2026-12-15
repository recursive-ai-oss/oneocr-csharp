"""Perfect-chooser ceilings of a pool's dev set for several candidate-list rules (cap, pale count, pale order).

Usage: uv run python -m train.docrank_ceiling POOL_ROOT SET [SET ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

from train.docrank_data import RankSet, ceiling

SPECS = [(12, 0, False), (12, 8, False), (12, 4, True), (16, 4, False), (16, 8, True), (20, 8, True)]

if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name in sys.argv[2:]:
        for mc, pk, pl in SPECS:
            cs = RankSet(root / name, max_c=mc, pale_keep=pk, pale_last=pl)
            n = sum(1 for _ in set(cs.pic.tolist()))
            print(f"{name:12s} max_c {mc:2d} pale_keep {pk} pale_last {int(pl)}: {ceiling(cs)}  cands/pic {len(cs) / n:.1f}", flush=True)
