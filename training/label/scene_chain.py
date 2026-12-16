#!/usr/bin/env python3
"""Keep/drop chain for generated device scenes that show several readouts (see gen/display_scene_ai.py).

    # 1. open-weight model: a box for every named readout, re-read of each box, a check for further numbers, and a no-display check
    uv run --no-project --with torch --with transformers --with accelerate --with pillow python -m label.scene_chain vlm \
        --gen DIR --out WORK
    # 2. our own display recognizer reads every verified crop (label/seg7_engine_agree.py on WORK/lines), then
    uv run python -m label.scene_chain assemble --gen DIR --work WORK --agree WORK/agree.jsonl --out SCENES

The text of a readout is always the string the picture was requested with. The model only proposes a box ("locate the digits X") and is
then shown just that box, with a margin; the readout counts as verified only when its reading of the crop equals the requested string
under the normalisation of label/seg7_keepcheck.py and our recognizer reads the same string. A box that fails stays in the picture as an
ignore region (something is there, the loss is not applied to it); a requested readout with no box at all, or more numbers on the display
than were requested, drops the whole picture. Nothing is ever edited into a different label. Pictures requested without any display are kept
as negatives when the model finds no digital display in them.

Model: Qwen3-VL-4B-Instruct (Apache-2.0 on its model card), the revision pinned in label/seg7_keepcheck.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from label.seg7_aiboxes import parse_box
from label.seg7_keepcheck import MODEL, PROMPT, REVISION, norm

BOX_PROMPT = (
    'Locate the group of digits that shows {role} ("{text}") on the device\'s electronic display. Give the box around those characters '
    'only, not around printed labels or units. Output one JSON list with a single object: [{{"bbox_2d": [x1, y1, x2, y2]}}] in '
    "0-1000 relative coordinates."
)
ALL_PROMPT = (
    "This is a crop of an electronic display. Read every number shown on it, in reading order, separated by spaces, including decimal "
    "points, colons and minus signs. Answer with only the characters, nothing else."
)
NEG_PROMPT = (
    "Does this photo show any electronic display with glowing or segment digits (an LED, LCD or VFD number display)? Answer yes or no."
)
LABEL_SOURCE = "prompt string; box proposed by the open-weight model, re-read, and read again by our display recognizer"
TOKEN = re.compile(r"-?\d[\d.:]*")


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def cmd_vlm(a) -> None:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    gen, out = Path(a.gen), Path(a.out)
    (out / "lines/images").mkdir(parents=True, exist_ok=True)
    specs = [json.loads(p.read_text()) for p in sorted((gen / "images").glob("*.json"))]
    done = set()
    dec = out / "decisions.jsonl"
    if dec.exists():
        done = {json.loads(line)["i"] for line in dec.read_text().splitlines() if line}
    specs = [s for s in specs if s["i"] not in done]
    proc = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="cuda").eval()

    def ask(imgs, texts, tokens=64, step=4):
        if len(imgs) > step:  # full-size photographs: keep the activations of one call small
            res = []
            for j in range(0, len(imgs), step):
                res += ask(imgs[j : j + step], texts[j : j + step], tokens, step)
            return res
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": t}]}] for t in texts]
        prompts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        inp = proc(text=prompts, images=imgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=tokens, do_sample=False)
        return [x.strip() for x in proc.batch_decode(g[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)]

    labels = []
    lab_path = out / "lines" / "labels.jsonl"
    if lab_path.exists():
        labels = [json.loads(x) for x in lab_path.read_text().splitlines() if x]
    B = 8
    with open(dec, "a") as fout:
        for k in range(0, len(specs), B):
            chunk = specs[k : k + B]
            imgs = [Image.open(gen / "images" / f"sc{s['i']:06d}.png").convert("RGB") for s in chunk]
            recs = {s["i"]: {"i": s["i"], "device": s["device"], "readouts": []} for s in chunk}
            # negatives
            neg = [(s, im) for s, im in zip(chunk, imgs, strict=True) if not s["readouts"]]
            if neg:
                for (s, _), ans in zip(neg, ask([im for _, im in neg], [NEG_PROMPT] * len(neg), 4), strict=True):
                    recs[s["i"]]["neg_answer"] = ans
            # boxes for every readout of the positives
            jobs = [(s, ro, im) for s, im in zip(chunk, imgs, strict=True) for ro in s["readouts"]]
            if jobs:
                boxes = ask([im for _, _, im in jobs], [BOX_PROMPT.format(role=ro["role"], text=ro["text"]) for _, ro, _ in jobs])
                crops, meta = [], []
                for (s, ro, im), raw in zip(jobs, boxes, strict=True):
                    w, h = im.size
                    bx = parse_box(raw)
                    r = {"role": ro["role"], "text": ro["text"], "box": None, "reading": None, "crop_ok": False}
                    recs[s["i"]]["readouts"].append(r)
                    if bx is None:
                        continue
                    x0, y0, x1, y1 = bx[0] * w, bx[1] * h, bx[2] * w, bx[3] * h
                    if y1 - y0 < 5 or x1 - x0 < 8:
                        continue
                    r["box"] = [x0, y0, x1, y1]
                    mx, my = 0.15 * (y1 - y0), 0.25 * (y1 - y0)
                    crops.append(im.crop((max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx)), min(h, int(y1 + my)))))
                    meta.append((s, r))
                if crops:
                    for (s, r), crop, rd in zip(meta, crops, ask(crops, [PROMPT] * len(crops), 32), strict=True):
                        r["reading"] = rd
                        r["crop_ok"] = norm(rd) == norm(r["text"]) and norm(rd) != ""
                        if r["crop_ok"]:
                            lid = f"sc{s['i']:06d}-{len(labels)}"
                            lc = crop.convert("L")
                            lc = lc.resize((max(8, round(lc.width * 48 / lc.height)), 48), Image.BICUBIC)
                            lc.save(out / "lines/images" / f"{lid}.png")
                            r["line_id"] = lid
                            labels.append({"id": lid, "text": r["text"], "vis": r["text"], "src": "ai-scene", "w": lc.width, "h": 48,
                                           "lang": "seg7", "device": s["device"], "wheel": False, "crop_reading": rd})  # fmt: skip
                # any further numbers on the display: read the padded union of the boxes
                for s, im in zip(chunk, imgs, strict=True):
                    bs = [r["box"] for r in recs[s["i"]]["readouts"] if r["box"]]
                    if not bs:
                        continue
                    hh = max(b[3] - b[1] for b in bs)
                    w, h = im.size
                    x0, y0 = min(b[0] for b in bs) - 0.6 * hh, min(b[1] for b in bs) - 0.6 * hh
                    x1, y1 = max(b[2] for b in bs) + 0.6 * hh, max(b[3] for b in bs) + 0.6 * hh
                    recs[s["i"]]["union"] = [max(0, x0), max(0, y0), min(w, x1), min(h, y1)]
                un = [(s, imgs[j]) for j, s in enumerate(chunk) if "union" in recs[s["i"]]]
                if un:
                    crops = []
                    for s, im in un:
                        u = recs[s["i"]]["union"]
                        crops.append(im.crop(tuple(int(v) for v in u)))
                    for (s, _), rd in zip(un, ask(crops, [ALL_PROMPT] * len(crops), 64), strict=True):
                        recs[s["i"]]["all_reading"] = rd
                        recs[s["i"]]["all_tokens"] = len(TOKEN.findall(rd))
            for s in chunk:
                fout.write(json.dumps(recs[s["i"]]) + "\n")
            fout.flush()
            lab_path.write_text("".join(json.dumps(x) + "\n" for x in labels))
            print(k + len(chunk), "/", len(specs), "lines", len(labels), flush=True)


def window_of(boxes) -> list[float]:
    hh = max(b[3] - b[1] for b in boxes)
    return [min(b[0] for b in boxes) - 0.25 * hh, min(b[1] for b in boxes) - 0.3 * hh,
            max(b[2] for b in boxes) + 0.25 * hh, max(b[3] for b in boxes) + 0.3 * hh]  # fmt: skip


def cmd_assemble(a) -> None:
    from PIL import Image

    gen, work, out = Path(a.gen), Path(a.work), Path(a.out)
    agree = {}
    for line in Path(a.agree).read_text().splitlines():
        if line:
            r = json.loads(line)
            agree[r["id"]] = r["agree"]
    stats = {"images": 0, "kept_positive": 0, "kept_negative": 0, "dropped": {}, "readouts": 0, "verified": 0, "ignored": 0}
    rows = []
    for line in (work / "decisions.jsonl").read_text().splitlines():
        d = json.loads(line)
        stats["images"] += 1
        spec = json.loads((gen / "images" / f"sc{d['i']:06d}.json").read_text())
        png = gen / "images" / f"sc{d['i']:06d}.png"
        why = None
        im = Image.open(png)
        w, h = im.size
        if not d["readouts"]:
            if d.get("neg_answer", "").lower().startswith("no"):
                lines, ignore, window = [], [], None
            else:
                why = "negative_has_display"
        else:
            lines, ignore, boxes = [], [], []
            for r in d["readouts"]:
                stats["readouts"] += 1
                if r["box"] is None:
                    why = "readout_without_box"
                    break
                x0, y0, x1, y1 = r["box"]
                quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                boxes.append(r["box"])
                if r["crop_ok"] and agree.get(r["line_id"], False):
                    lines.append({"quad": quad, "text": r["text"]})
                    stats["verified"] += 1
                else:
                    ignore.append([x0, y0, x1, y1])
                    stats["ignored"] += 1
            if why is None and not lines:
                why = "nothing_verified"
            if why is None and d.get("all_tokens", 0) > len(d["readouts"]):
                why = "more_numbers_than_requested"
            if why is None:
                for i, b in enumerate(boxes):
                    for b2 in boxes[:i]:
                        if iou(b, b2) > 0.3:
                            why = "overlapping_boxes"
            window = window_of(boxes) if why is None else None
        if why:
            stats["dropped"][why] = stats["dropped"].get(why, 0) + 1
            continue
        split = "val" if int(hashlib.sha1(str(d["i"]).encode()).hexdigest(), 16) % 20 == 0 else "train"
        sid = f"sc-{d['i']:06d}-t0"
        for sub in ("images", "truth"):
            (out / split / sub).mkdir(parents=True, exist_ok=True)
        dst = out / split / "images" / f"{sid}.jpg"
        im.convert("RGB").save(dst, quality=93)
        tr = {"id": sid, "image": dst.name, "source": "ai-scene", "size": [w, h], "lines": lines, "ignore": ignore}
        if window is not None:
            x0, y0, x1, y1 = window
            tr["window"] = [max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)]
        (out / split / "truth" / f"{sid}.json").write_text(json.dumps(tr))
        rows.append({"id": sid, "request": d["i"], "device": d["device"], "split": split, "verified": len(lines), "ignored": len(ignore),
                     "prompt": spec["prompt"], "label_source": LABEL_SOURCE})
        stats["kept_negative" if not lines else "kept_positive"] += 1
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vlm")
    v.add_argument("--gen", required=True)
    v.add_argument("--out", required=True)
    s = sub.add_parser("assemble")
    s.add_argument("--gen", required=True)
    s.add_argument("--work", required=True)
    s.add_argument("--agree", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_vlm(a) if a.cmd == "vlm" else cmd_assemble(a)


if __name__ == "__main__":
    main()
