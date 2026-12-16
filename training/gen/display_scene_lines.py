#!/usr/bin/env python3
"""Recognizer crops of generated in-scene device pictures, cut the way a window finder and a refiner leave them.

    python -m gen.display_scene_lines --scenes SCENES --out OUT [--copies 8] [--seed N]

SCENES is the scene layout of `label/scene_chain.py` (`train/images`, `train/truth`: every verified readout has a line box and the readout the
generator was asked to draw). Each line is cut `--copies` times with the margin and end-shift jitter of `gen.display_fold_lines.jitter_crop`
(the refiner's boxes sit a little inside or outside the readout), after the picture is shrunk by a random factor so that readouts that are
small in the frame arrive as soft, low-resolution crops. A readout that has a neighbour on the same row is sometimes cut with a sliver of it, the
way a loose box does. The label is the generator's text for that line; nothing is read off an image. OUT has `images/` and `labels.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

from gen.display_fold_lines import jitter_crop


def box_of(q) -> list[float]:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--copies", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261216)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rnd = random.Random(a.seed)
    rows = []
    for tf in sorted((Path(a.scenes) / "train" / "truth").glob("*.json")):
        t = json.loads(tf.read_text())
        if not t["lines"]:
            continue
        base = Image.open(Path(a.scenes) / "train" / "images" / t["image"]).convert("L")
        for i, ln in enumerate(t["lines"]):
            text = "".join((ln.get("text") or "").split())
            if not text:
                continue
            b = box_of(ln["quad"])
            for c in range(a.copies):
                f = rnd.choice([1.0, 1.0, 0.7, 0.5, 0.35])  # picture shrunk before the cut: a readout that is small in the frame
                img = base if f == 1.0 else base.resize((max(8, round(base.width * f)), max(8, round(base.height * f))), Image.BILINEAR)
                bb = [v * f for v in b]
                if rnd.random() < 0.25:  # loose box: also takes a sliver of the readout to the right or left
                    h = bb[3] - bb[1]
                    if rnd.random() < 0.5:
                        bb[2] += rnd.uniform(0.2, 0.6) * h
                    else:
                        bb[0] -= rnd.uniform(0.2, 0.6) * h
                cr = jitter_crop(img, bb, rnd)
                if cr is None:
                    continue
                rid = f"scj-{t['id']}-{i}-{c}"
                cr.save(out / "images" / f"{rid}.png")
                rows.append({"id": rid, "text": text, "src": "ai-scene-jit", "device": t.get("source", "ai-scene"), "scale": f})
    (out / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"crops": len(rows)}))


if __name__ == "__main__":
    main()
