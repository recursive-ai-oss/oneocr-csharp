"""The verifier's own choice on a dump made with `--verifier`, scored like the ranker (same pool, same thresholds at 1% and 2% of dev_neg).

Usage: uv run python -m train.docrank_baseline DEV_DIR NEG_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from train.docrank_data import RankSet, ceiling, evaluate


def main() -> None:
    dev, neg = RankSet(Path(sys.argv[1])), RankSet(Path(sys.argv[2]))
    res = evaluate(dev, neg, dev.p, neg.p)
    res["ceiling"] = ceiling(dev)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
