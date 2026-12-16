#!/usr/bin/env python3
"""Markdown tables from `eval.display_pool_oof` and `eval.display_pool_read` output.

    python -m eval.display_pool_table --oof OOF.json --read READ.json [--thr 0.3] [--finder oof] [--ref ref020] [--new oofref]

Rows: pooled, each pool of origin, each source; columns: finder coverage, windows and false windows per photograph, and for the reference
refiner and the out-of-fold refiner the line recall (IoU 0.5) and extras per photograph. A second table gives the reading of the found
lines (values exact and line CER on the sources that carry truth text), next to the recognizer on the truth boxes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True)
    ap.add_argument("--read")
    ap.add_argument("--thr", default="0.3")
    ap.add_argument("--finder", default="oof")
    ap.add_argument("--ref", default="ref020")
    ap.add_argument("--new", default="oofref")
    a = ap.parse_args()
    oof = json.loads(Path(a.oof).read_text())
    keys = [k.split("|", 2)[2] for k in oof if k.startswith(f"{a.finder}|{a.thr}|")]
    order = ["ALL", *sorted(k for k in keys if k.startswith("pool:")), *sorted(k for k in keys if k.startswith("source:"))]
    print(
        f"| group | photos | readouts | covered % | windows / false per photo | recall % {a.ref} | extras {a.ref} | "
        f"recall % {a.new} | extras {a.new} |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for k in order:
        f = oof[f"{a.finder}|{a.thr}|{k}"]
        r = oof.get(f"{a.finder}+{a.ref}|{a.thr}|{k}", {})
        n = oof.get(f"{a.finder}+{a.new}|{a.thr}|{k}", {})
        print(
            f"| {k} | {f['photos']} | {f['readouts']} | {f['covered_pct']} | {f['windows_per_photo']} / {f['false_per_photo']} | "
            f"{r.get('line_recall_pct', '')} | {r.get('extras_per_photo', '')} | "
            f"{n.get('line_recall_pct', '')} | {n.get('extras_per_photo', '')} |"
        )
    if a.read:
        rd = json.loads(Path(a.read).read_text())
        print("\n| group | lines | variant | found % | values exact % | exact of found % | empty reads % | line CER % |")
        print("|---|---|---|---|---|---|---|---|")
        groups = sorted({k.split("|", 1)[1] for k in rd if "|" in k})
        for g in ["ALL", *[x for x in groups if x != "ALL"]]:
            for v in ("truth boxes", a.ref, a.new):
                r = rd.get(f"{v}|{g}")
                if r:
                    print(
                        f"| {g} | {r['lines']} | {v} | {r['found_pct']} | {r['exact_pct']} | {r['exact_of_found_pct']} | "
                        f"{r['empty_reads_of_found_pct']} | {r['line_cer_pct']} |"
                    )
        if rd.get("_wrong_readings"):
            print("\nwrong readings by kind (text sources):", json.dumps(rd["_wrong_readings"]))
        if "reporter" in rd:
            print("\nreporter photographs:", json.dumps({k: v for k, v in rd["reporter"].items() if k != "detail"}))


if __name__ == "__main__":
    main()
