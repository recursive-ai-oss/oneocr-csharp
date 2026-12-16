#!/usr/bin/env python3
"""Markdown table of out-of-fold runs: window coverage, line recall, values exact, line CER, false windows and extras per photo.

    python -m eval.display_pool_summary NAME=DIR [NAME=DIR ...] [--groups ALL pool:eval2 source:wikimedia_commons ...]

DIR holds `oof.json` (eval.display_pool_oof) and `read.json` (eval.display_pool_read_folds). For a tile-filter run give `NAME=DIR+tf.json`: the
line recall and extras come from that file and the values/CER from its own read.json (`tf.read.json` next to it).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GROUPS = ["ALL", "pool:eval2", "source:wikimedia_commons", "pool:dev1", "pool:dev2", "pool:yh2", "source:yuva_eb", "source:rf_meter_reader"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--groups", nargs="+", default=GROUPS)
    a = ap.parse_args()
    print("| run | group | photos | covered % | line recall % | values exact % | line CER % | false win/photo | extras/photo |")
    print("|---|---|---|---|---|---|---|---|---|")
    for spec in a.runs:
        name, d = spec.split("=", 1)
        tf = None
        if "+" in d:
            d, tf = d.split("+", 1)
        oof = json.loads((Path(d) / "oof.json").read_text())
        rp = Path(d) / "read.json" if tf is None else Path(tf).with_suffix(".read.json")
        read = json.loads(rp.read_text()) if rp.exists() else {}
        tfj = json.loads(Path(tf).read_text()) if tf else None
        tau = None if tf is None else [k.split("|")[0] for k in tfj if not k.startswith("tau=None")][-1]  # the filter's last tau
        for g in a.groups:
            o = oof.get(f"oof+oofref|0.3|{g}")
            if o is None:
                continue
            r = read.get(f"fold model|fold refiner lines|{g}", {})
            rec, ext = o["line_recall_pct"], o["extras_per_photo"]
            if tfj:
                t = tfj.get(f"{tau}|{g}")
                rec, ext = t["line_recall_pct"], t["extras_per_photo"]
            print(
                f"| {name} | {g} | {o['photos']} | {o['covered_pct']} | {rec} | {r.get('exact_pct', '')} | {r.get('line_cer_pct', '')} | "
                f"{o['false_per_photo']} | {ext} |"
            )
        docs = oof.get("_docs", {})
        fw = sum(v["false_windows"] for k, v in docs.items() if not k.startswith("negatives"))
        pg = sum(v["pages"] for k, v in docs.items() if not k.startswith("negatives"))
        neg = docs.get(next((k for k in docs if k.startswith("negatives")), ""), {})
        print(f"| {name} | document pages | {pg} | false windows: {fw} | display-free pictures: {neg.get('false_windows', '')} windows on {neg.get('pages', '')} | | | | |")


if __name__ == "__main__":
    main()
