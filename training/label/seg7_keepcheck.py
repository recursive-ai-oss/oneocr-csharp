#!/usr/bin/env python3
"""Keep/drop gate for generated device photos: an open-weight vision-language model reads each cell's display and the cell is kept only if
its reading equals the prompt's intended string under a fixed normalisation. The model never supplies a label: the text of a kept cell is
the prompt's string, a mismatch drops the cell.

    uv run --no-project --with torch --with transformers --with accelerate --with pillow python -m label.seg7_keepcheck \
        --cells DIR/cells.jsonl --images DIR/images --out OUT.jsonl [--limit N]

Model: Qwen3-VL-4B-Instruct (Apache-2.0 on its model card), pinned revision below. Normalisation (`norm`): keep only the characters
0-9 . : - of the string; so spaces, slashes, units, letters and quotes are ignored, while a missing or extra digit, point, colon or minus
is a mismatch. The same function is applied to the prompt string and to the reading.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
PROMPT = (
    "This is a photo of a device with a numeric display. Read exactly the characters shown on the display, including decimal points, "
    "colons and minus signs. If the display shows several numbers, give them in reading order separated by spaces. "
    "Answer with only the characters, nothing else."
)


def norm(s: str) -> str:
    return re.sub(r"[^0-9.:\-]", "", s)


def norm_strict(s: str) -> str:
    """Like `norm` but spaces between characters are kept (collapsed to one), so a gap inside a number or a stray slash is a mismatch."""
    return re.sub(r" +", " ", re.sub(r"[^0-9.:\- ]", "", s.replace("/", "#"))).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only-unchecked", action="store_true")
    ap.add_argument("--only-checked", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = [json.loads(line) for line in Path(a.cells).read_text().splitlines() if line]
    if a.only_unchecked:
        rows = [r for r in rows if not r["checked"]]
    if a.only_checked:
        rows = [r for r in rows if r["checked"]]
    if a.limit:
        rows = rows[: a.limit]
    done = set()
    out = Path(a.out)
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines() if line}
    rows = [r for r in rows if r["id"] not in done]
    proc = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="cuda").eval()
    with open(out, "a") as f:
        for i in range(0, len(rows), a.batch):
            chunk = rows[i : i + a.batch]
            msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}] for _ in chunk]
            texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            imgs = [Image.open(Path(a.images) / f"{r['id']}.jpg").convert("RGB") for r in chunk]
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=32, do_sample=False)
            reads = proc.batch_decode(gen[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)
            for r, rd in zip(chunk, reads, strict=True):
                rd = rd.strip()
                f.write(json.dumps({"id": r["id"], "reading": rd, "match": norm(rd) == norm(r["text"]) and norm(rd) != "",
                                    "strict": norm_strict(rd) == norm_strict(r["text"]) and norm(rd) != ""}) + "\n")
            f.flush()
            print(i + len(chunk), "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
