"""Write a reduced copy of configs/lines-ms-v1.yaml: a few thousand training and dev lines per language, for the script identifier's replay
when it gains a class (the seven-segment display). Same fonts, texts and mixes as the full sets, so the lines look like the ones the
identifier was first trained on.

  uv run python -m gen.id_replay_cfg configs/lines-ms-v1.yaml OUT.yaml [--train N] [--dev N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

LANGS = ["zhhans", "zhhant", "ja", "ko", "ar", "fa", "ur", "he", "hi", "bn", "ta", "te", "gu", "pa", "kn", "ml", "or"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--dev", type=int, default=400)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.src).read_text(encoding="utf-8"))
    sets = {}
    for name, s in cfg["sets"].items():
        lang, kind = name.rsplit("_", 1)
        if lang in LANGS and kind in ("train", "dev"):
            sets[name] = {**s, "n": a.train if kind == "train" else a.dev}
    cfg["sets"] = sets
    cfg["name"] = "lines-id-replay"
    Path(a.out).write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(len(sets), "sets")


if __name__ == "__main__":
    main()
