"""Line-level CER of recognizer checkpoints on dev crop sets (plain and annotated), side by side.

    uv run python -m eval.annot_lines --checkpoint A.pt [--checkpoint B.pt ...] --set plain=DIR --set ruby=DIR ... [--json OUT]

Each --set DIR holds per-language directories of materialised crops (eval.ms_lines materialize). Prints CER per set, language and kind
(clean / scan / mixed / vertical) in a table with one column per checkpoint; no label is read from a model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.ms_lines import DevSet, hyps_of, kind_of, load_model
from models.crnn import input_height
from rapidfuzz.distance import Levenshtein


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--set", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--json")
    a = ap.parse_args()
    out: dict = {}
    for ck_path in a.checkpoint:
        model, ck = load_model(ck_path)
        res: dict = {}
        for spec in a.set:
            name, root = spec.split("=", 1)
            for lang_dir in sorted(Path(root).iterdir()):
                data = DevSet(lang_dir, ck["charset"], input_height(model.config))
                hyp = hyps_of(model, data, ck["charset"])
                acc: dict[str, list[int]] = {}
                for i, h in enumerate(hyp):
                    for k in ("all", kind_of(data.rows[i])):
                        e = acc.setdefault(k, [0, 0])
                        e[0] += Levenshtein.distance(h, data.texts[i])
                        e[1] += len(data.texts[i])
                res[f"{name}/{lang_dir.name}"] = {k: round(100 * e[0] / max(1, e[1]), 3) for k, e in acc.items()}
        out[Path(ck_path).parent.name + "/" + Path(ck_path).name] = res
    names = list(out)
    keys = sorted({k for r in out.values() for k in r})
    print("set/lang".ljust(26), *[n[-34:].ljust(36) for n in names])
    for k in keys:
        print(k.ljust(26), *[" ".join(f"{kk}={v}" for kk, v in out[n].get(k, {}).items()).ljust(36) for n in names])
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
