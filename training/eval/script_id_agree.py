"""Script identifier 0.4.0 against its parent on the lines that are not displays.

    uv run python -m eval.script_id_agree --old OLD.pt --new NEW.pt --dev DEV_ROOT [--json OUT]

DEV_ROOT holds <family>/<language> crop sets (train/script_id.py). For every language the two models' predictions are compared on the same
crops: agreement, each model's accuracy, and how many of the new model's differing predictions are the display class. Display recall is
read on the display crops (family `seg7`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.script_id import LABELS, ScriptID, use_labels
from train.script_id import dev_sets, predict


def load(path: str):
    ck = torch.load(path, map_location="cuda", weights_only=False)
    use_labels(ck["config"]["classes"])
    model = ScriptID(ck["config"]).to("cuda")
    model.load_state_dict(ck["model"])
    return model.eval(), ck["config"]["classes"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    use_labels(17)
    sets = dev_sets(Path(a.dev), 32)
    names17 = [n for n, _ in LABELS]
    preds = {}
    for tag, path in (("old", a.old), ("new", a.new)):
        model, classes = load(path)
        names = [n for n, _ in LABELS]
        preds[tag] = {lang: np.array([names[i] for i in predict(model, data)[0]]) for lang, cls, data in sets}
    use_labels(17)
    out, tot, agree, disp_fp = {}, 0, 0, 0
    for lang, cls, data in sets:
        o, n = preds["old"][lang], preds["new"][lang]
        if cls == "seg7":
            out[lang] = {"lines": len(n), "new_recall": float((n == "seg7").mean())}
            continue
        keep = np.array([any(ch.isalpha() for ch in r["text"]) or cls == "latn" for r in data.rows])
        o, n = o[keep], n[keep]
        out[lang] = {"lines": int(keep.sum()), "agreement": float((o == n).mean()), "old_acc": float((o == cls).mean()), "new_acc": float((n == cls).mean()),
                     "new_as_display": int((n == "seg7").sum())}  # fmt: skip
        tot += len(n)
        agree += int((o == n).sum())
        disp_fp += int((n == "seg7").sum())
    res = {"languages": out, "non_display_lines": tot, "agreement": agree / tot, "predicted_display": disp_fp}
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")
    _ = names17


if __name__ == "__main__":
    main()
