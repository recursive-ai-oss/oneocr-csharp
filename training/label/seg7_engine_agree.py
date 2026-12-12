"""Second opinion for generated-photo lines: our own display recognizer reads each accepted crop and the line stays only if the reading
equals the intended string (spaces ignored). Used together with the open-weight model's keep check, so a cell has to pass both.

    uv run python -m label.seg7_engine_agree --lines DIR/lines --checkpoint CKPT --out OUT.jsonl

The recognizer is our own network, trained on exact-truth synthetic lines; it only keeps or drops, the text is never replaced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.ms_lines import DevSet, hyps_of, load_model
from models.crnn import input_height


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, ck = load_model(a.checkpoint)
    charset = ck["charset"]
    data = DevSet(Path(a.lines), charset, input_height(model.config))
    hyp = hyps_of(model, data, charset)
    with open(a.out, "w") as f:
        for i, h in enumerate(hyp):
            ref = data.logical[i]
            f.write(json.dumps({"id": data.ids[i], "reading": h, "agree": "".join(h.split()) == "".join(ref.split())}) + "\n")
    print(sum(1 for _ in open(a.out)), "lines")


if __name__ == "__main__":
    main()
