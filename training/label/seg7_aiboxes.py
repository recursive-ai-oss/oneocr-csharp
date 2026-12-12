#!/usr/bin/env python3
"""Detector boxes and recognizer line crops for kept generated device photos.

    uv run --no-project --with torch --with transformers --with accelerate --with pillow python -m label.seg7_aiboxes \
        --cells cells.jsonl --keep keep.jsonl --images DIR --out OUT

For every cell that passed the keep check (label/seg7_keepcheck.py), the open-weight model is asked for a box around the characters shown on
the display (a proposal, in 0-1000 relative coordinates). The box is accepted only if the model, shown just that crop (with a margin), reads
a string equal to the prompt's intended string under the same normalisation as the keep check. The text of an accepted line is always the
prompt's string; a box that fails the re-read is dropped, never adjusted. Output in the trainers' formats:
`<out>/panels/{images,truth}` (the
display-panel detector format, `lines` with a quad per readout, `window`, `ignore`) and `<out>/lines/{images,labels.jsonl}` (48 px grey
line crops).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from label.seg7_keepcheck import MODEL, PROMPT, REVISION, norm

BOX_PROMPT = (
    "Locate the numeric characters shown on the device's display (all of its digits, decimal points, colons and minus signs, "
    "but not printed "
    'labels or units). Output one JSON list with a single object: [{"bbox_2d": [x1, y1, x2, y2]}] in 0-1000 relative coordinates.'
)


def parse_box(s: str):
    m = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", s)
    if not m:
        return None
    x0, y0, x1, y1 = (float(v) for v in m.groups())
    if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
        return None
    return x0 / 1000, y0 / 1000, x1 / 1000, y1 / 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--keep", required=True, help="keep-check output; cells with match=true are processed")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cells = {r["id"]: r for r in map(json.loads, Path(a.cells).read_text().splitlines()) if r}
    keep = {r["id"] for r in map(json.loads, Path(a.keep).read_text().splitlines()) if r and r["match"]}
    todo = [cells[i] for i in sorted(keep) if i in cells]
    proc = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="cuda").eval()

    def ask(img, text):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        t = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[t], images=[img], return_tensors="pt").to("cuda")
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=64, do_sample=False)
        return proc.batch_decode(g[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip()

    out = Path(a.out)
    for sub in ("panels/images", "panels/truth", "lines/images"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    labels = []
    n_box = 0
    for k, r in enumerate(todo):
        img = Image.open(Path(a.images) / f"{r['id']}.jpg").convert("RGB")
        box = parse_box(ask(img, BOX_PROMPT))
        if box is None:
            continue
        w, h = img.size
        x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
        mx, my = 0.15 * (y1 - y0), 0.25 * (y1 - y0)
        crop = img.crop((max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx)), min(h, int(y1 + my))))
        if norm(ask(crop, PROMPT)) != norm(r["text"]):
            continue
        n_box += 1
        pid = r["id"]
        img.save(out / "panels/images" / f"{pid}.png")
        quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        hh = y1 - y0
        win = [x0 - 0.5 * hh, y0 - 0.4 * hh, x1 + 0.5 * hh, y1 + 0.4 * hh]
        (out / "panels/truth" / f"{pid}.json").write_text(
            json.dumps(
                {
                    "id": pid,
                    "size": [w, h],
                    "lines": [{"quad": quad, "text": r["text"]}],
                    "ignore": [],
                    "window": win,
                    "tech": "seg7-ai",
                    "source": "ai_generated_photo",
                    "device": r["device"],
                    "wheel": False,
                    "text_exact": True,
                }
            )
        )
        lc = crop.convert("L")
        lc = lc.resize((max(8, round(lc.width * 48 / lc.height)), 48), Image.BICUBIC)
        lc.save(out / "lines/images" / f"{pid}.png")
        labels.append(
            {"id": pid, "text": r["text"], "src": "ai-photo", "w": lc.width, "h": 48, "lang": "seg7", "device": r["device"], "wheel": False}
        )
        if k % 50 == 0:
            print(k, "/", len(todo), "accepted", n_box, flush=True)
    (out / "lines/labels.jsonl").write_text("".join(json.dumps(x) + "\n" for x in labels))
    print(f"{n_box} of {len(todo)} cells accepted")


if __name__ == "__main__":
    main()
