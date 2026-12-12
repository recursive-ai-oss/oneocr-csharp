"""Decimal-point reading of display line crops: how often a model gets the point right, for one or more checkpoints on the same lines.

    uv run python -m eval.seg7_dp --model NAME=CKPT [--model ...] --lines DIR [--lines DIR ...] [--json OUT]

DIR is a line set (images/*.png and labels.jsonl, as written by `gen.seg7 png`). Per set and model: line CER (whitespace removed, as `eval.seg7_lines`),
and, split by whether the reference holds a point:
  * with a point: exact-value accuracy, and point accuracy (the hypothesis holds the same number of points, whatever the digits),
  * without a point: false-point rate (the hypothesis holds a point) and exact-value accuracy.
Greedy CTC reading of the fp32 checkpoint, bf16 autocast off, so the numbers do not move with the batch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.ms_lines import DevSet, hyps_of, load_model
from eval.seg7_lines import cer, squash
from models.crnn import input_height


def dp_report(hyps: list[str], refs: list[str]) -> dict:
    hs, rs = [squash(h) for h in hyps], [squash(r) for r in refs]
    w = [i for i, r in enumerate(rs) if "." in r]
    n = [i for i, r in enumerate(rs) if "." not in r]
    out = {"lines": len(rs), "cer": cer(hyps, refs), "exact": 100.0 * sum(h == r for h, r in zip(hs, rs, strict=True)) / max(1, len(rs))}
    out["with_dp"] = {"lines": len(w), "exact": 100.0 * sum(hs[i] == rs[i] for i in w) / max(1, len(w)),
                      "dp_count_right": 100.0 * sum(hs[i].count(".") == rs[i].count(".") for i in w) / max(1, len(w)),
                      "dp_missed": 100.0 * sum(hs[i].count(".") < rs[i].count(".") for i in w) / max(1, len(w)),
                      "digits_right": 100.0 * sum(hs[i].replace(".", "") == rs[i].replace(".", "") for i in w) / max(1, len(w))}  # fmt: skip
    out["without_dp"] = {"lines": len(n), "exact": 100.0 * sum(hs[i] == rs[i] for i in n) / max(1, len(n)),
                         "false_dp": 100.0 * sum("." in hs[i] for i in n) / max(1, len(n))}  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="NAME=CKPT")
    ap.add_argument("--lines", action="append", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    res: dict = {}
    for item in a.model:
        name, ckpt = item.split("=", 1)
        model, ck = load_model(ckpt)
        charset = ck["charset"]
        for d in a.lines:
            data = DevSet(Path(d), charset, input_height(model.config))
            data.texts = data.logical
            hyps = hyps_of(model, data, charset, amp=False)
            res.setdefault(d, {})[name] = dp_report(hyps, data.logical)
    for d, by in res.items():
        print(d)
        for name, r in by.items():
            print(f"  {name:12s} CER {r['cer']:.2f}  exact {r['exact']:.1f}  | with dp ({r['with_dp']['lines']}): exact {r['with_dp']['exact']:.1f} dp-count {r['with_dp']['dp_count_right']:.1f} "
                  f"missed {r['with_dp']['dp_missed']:.1f} digits {r['with_dp']['digits_right']:.1f} | no dp ({r['without_dp']['lines']}): false-dp {r['without_dp']['false_dp']:.1f}")  # fmt: skip
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
