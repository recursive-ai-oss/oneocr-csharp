"""Dev and calibration crops of the script families, line-level scoring, and the CTC decoding helpers the calibration uses.

    uv run python -m eval.ms_lines materialize --packs DIR --out DIR --family cjk [--which dev|calib]
    uv run python -m eval.ms_lines score --checkpoint best.pt --dev DIR --family cjk [--counts class_counts.json] [--json OUT]
    uv run python -m eval.ms_lines counts --packs DIR --family cjk --out class_counts.json

`materialize` degrades the clean dev (or calibration) packs once with a fixed seed into 48 px PNG crops, so every model and every
black-box competitor reads identical pixels. Dev lines alternate light ("clean") and held-out-range ("scan") degradation; calibration
lines cycle through the training, held-out and light draws so the confidence statistics cover all of them. Each line's label is kept
in logical order (`text`) and in print order (`vis`, what a recognizer can emit); scoring is in print order, and in logical order
for right-to-left families by putting the recognizer's output through the same reordering the reading engine applies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from rapidfuzz.distance import Levenshtein

from data.families_ms import FAMILIES, LANG_ORDER
from data.visual_order import reorder
from degrade.gpu import degrade
from models import build
from models.crnn import input_height
from train.data import LineSet, to_input

BASE = Path(__file__).resolve().parents[1]
BUCKETS = [(0, 0, "unseen"), (1, 9, "1-9"), (10, 49, "10-49"), (50, 199, "50-199"), (200, 999, "200-999"), (1000, 10**12, "1000+")]


def read_pack(d: Path) -> tuple[list[dict], np.memmap]:
    rows = [json.loads(ln) for ln in (d / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln]
    return rows, np.memmap(d / "clean.u8", dtype=np.uint8, mode="r")


def materialize(packs: Path, out: Path, family: str, which: str, seed: int = 20262159, pack_of=None, names: list[str] | None = None, langs: set[str] | None = None) -> None:
    """`pack_of(lang, prefix)` names the pack a language is read from (default `<prefix>_<which>`), `names` the degradation draws to cycle through, `langs` limits the languages."""
    fam = FAMILIES[family]
    sides = yaml.safe_load((BASE / "configs/ms-degrade.yaml").read_text(encoding="utf-8"))["gpu_degrade"]
    for lang, prefix in fam["langs"].items():
        if langs and lang not in langs:
            continue
        li = LANG_ORDER.index(lang)
        pack = pack_of(lang, prefix) if pack_of else f"{prefix}_{which}"
        if not (packs / pack).exists():
            continue
        rows, mm = read_pack(packs / pack)
        d = out / lang
        (d / "images").mkdir(parents=True, exist_ok=True)
        g = torch.Generator(device="cuda")
        g.manual_seed(seed + li)
        names = names or (["clean", "heldout"] if which in ("dev", "webdev") else ["train", "heldout", "clean"])
        labels = []
        for s in range(0, len(rows), 250):
            idx = list(range(s, min(s + 250, len(rows))))
            wmax = max(rows[i]["w"] for i in idx)
            x = np.full((len(idx), 1, 48, wmax), 255, dtype=np.uint8)
            for k, i in enumerate(idx):
                r = rows[i]
                x[k, 0, :, : r["w"]] = mm[r["off"] : r["off"] + 48 * r["w"]].reshape(48, r["w"])
            x, w = torch.from_numpy(x).cuda(), torch.tensor([rows[i]["w"] for i in idx]).cuda()
            img = [None] * len(idx)
            w48 = [0] * len(idx)
            for si, name in enumerate(names):
                sub = list(range(si, len(idx), len(names)))
                if not sub:
                    continue
                im, ww, _ = degrade(x[sub], w[sub], sides[name], g)
                im = im.cpu().numpy()
                for n, j in enumerate(sub):
                    img[j], w48[j] = im[n, 0, :, : int(ww[n])], int(ww[n])
            for k, i in enumerate(idx):
                r = rows[i]
                png = d / "images" / (r["id"] + ".png")
                Image.fromarray(img[k], mode="L").save(png)
                labels.append({"id": r["id"], "text": r["text"], "vis": reorder(r["text"], bool(r.get("rtl"))) if fam["rtl"] else r["text"],
                               "w": w48[k], "h": 48, "lang": lang, "degr": names[k % len(names)], "vertical": r["vertical"],
                               "src": r["src"], "font": r["font"], "sha256": hashlib.sha256(png.read_bytes()).hexdigest()})  # fmt: skip
        (d / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels), encoding="utf-8")
        print(f"{lang}: {len(labels)} crops -> {d}", flush=True)


def kind_of(r: dict) -> str:
    """Table kind of a dev line: vertical, mixed (a Latin run inside), else clean or scan by its degradation."""
    if r["vertical"]:
        return "vertical"
    if r["src"] == "mixed":
        return "mixed"
    return "scan" if r["degr"] == "heldout" else "clean"


class DevSet(LineSet):
    """Materialised crops read at the model's input height (resized with bicubic antialiased resampling when it is not 48)."""

    batch = LineSet.batch
    epoch_batches = LineSet.epoch_batches

    def __init__(self, root: Path, charset: list[str], height: int = 48, limit: int | None = None):
        rows = [json.loads(ln) for ln in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln]
        if limit and limit < len(rows):  # blocks of two consecutive lines (one light, one heavy degradation), so both kinds keep their share
            block = max(2, 2 * (len(rows) // limit))
            rows = [r for i, r in enumerate(rows) if i % block < 2][:limit]
        index = {c: i for i, c in enumerate(charset)}
        self.rows = rows
        self.images = []
        for r in rows:
            with Image.open(root / "images" / (r["id"] + ".png")) as im:
                im = im.convert("L")
                if im.height != height:
                    im = im.resize((max(1, round(im.width * height / im.height)), height), Image.BICUBIC)
                self.images.append(np.asarray(im, dtype=np.uint8))
        self.texts = [r["vis"] for r in rows]
        self.logical = [r["text"] for r in rows]
        self.ids = [r["id"] for r in rows]
        self.targets = [[index.get(c, 0) for c in t] for t in self.texts]
        self.widths = [im.shape[1] for im in self.images]


def greedy(logits: torch.Tensor, charset: list[str]) -> str:
    ids = logits.argmax(-1).tolist()
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(charset[i])
        prev = i
    return "".join(out)


@torch.no_grad()
def logits_of(model, data: DevSet, device: str = "cuda", batch_size: int = 64, limit: int | None = None, amp: bool = True):
    """Yields (line index, logits [T, classes] fp32 on the CPU) for the first `limit` lines, narrowest first."""
    model.eval()
    n = min(len(data), limit or len(data))
    order = sorted(range(n), key=lambda i: data.widths[i])
    for s in range(0, n, batch_size):
        idx = order[s : s + batch_size]
        x, widths = data.batch(idx)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device == "cuda"):
            logits = model(to_input(x, device), widths)
        logits = logits.float().cpu()
        for k, i in enumerate(idx):
            yield i, logits[k, : model.out_len(int(widths[k]))]


def hyps_of(model, data: DevSet, charset: list[str], device: str = "cuda", batch_size: int = 64, limit: int | None = None,
            amp: bool = True) -> list[str]:
    n = min(len(data), limit or len(data))
    out = [""] * n
    for i, lg in logits_of(model, data, device, batch_size, limit, amp):
        out[i] = greedy(lg, charset)
    return out


def evaluate_dev(model, data: DevSet, charset: list[str], device: str = "cuda", limit: int | None = None, amp: bool = True) -> dict:
    """Print-order line CER (edit distance over characters / reference characters)."""
    hyp = hyps_of(model, data, charset, device, limit=limit, amp=amp)
    err = sum(Levenshtein.distance(h, data.texts[i]) for i, h in enumerate(hyp))
    tot = sum(len(data.texts[i]) for i in range(len(hyp)))
    return {"cer": err / max(1, tot), "lines": len(hyp)}


def count_classes(packs: Path, family: str) -> dict[str, int]:
    """Occurrences of every character in the family's train and rare packs (the class-frequency buckets of the table)."""
    counts: dict[str, int] = {}
    for prefix in FAMILIES[family]["langs"].values():
        for kind in ("train", "rare"):
            for d in sorted(packs.glob(f"{prefix}_{kind}*")):
                for ln in (d / "labels.jsonl").read_text(encoding="utf-8").splitlines():
                    for c in json.loads(ln)["text"]:
                        counts[c] = counts.get(c, 0) + 1
    return counts


def bucket_of(n: int) -> str:
    return next(name for lo, hi, name in BUCKETS if lo <= n <= hi)


def logical_of(hyp: str, rtl: bool) -> str:
    """The recognizer's print-order output in logical order: the reading engine decides the paragraph direction from the letters."""
    return reorder(hyp) if rtl else hyp


def score(hyps: list[str], data: DevSet, rtl: bool, counts: dict[str, int] | None, visual: bool = True) -> dict:
    """CER overall and per kind (print order and logical order), WER on logical text where it has spaces, per class-frequency bucket."""
    per: dict[str, list[int]] = {}
    bucket_err: dict[str, list[int]] = {b[2]: [0, 0] for b in BUCKETS}
    for i, h in enumerate(hyps):
        r = data.rows[i]
        ref, lref = data.texts[i], data.logical[i]
        if not visual:  # a model trained on logical-order labels already answers in logical order
            ref, lh = lref, h
        else:
            lh = logical_of(h, rtl)
        e, le = Levenshtein.distance(h, ref), Levenshtein.distance(lh, lref)
        wref = lref.split()
        we = Levenshtein.distance(lh.split(), wref)
        for k in ("all", kind_of(r)):
            a = per.setdefault(k, [0] * 7)
            a[0] += e
            a[1] += len(ref)
            a[2] += le
            a[3] += len(lref)
            a[4] += we
            a[5] += len(wref)
            a[6] += 1
        if counts is not None:
            for op in Levenshtein.opcodes(ref, h):
                if op.tag in ("replace", "delete"):
                    for c in ref[op.src_start : op.src_end]:
                        bucket_err[bucket_of(counts.get(c, 0))][0] += 1
            for c in ref:
                bucket_err[bucket_of(counts.get(c, 0))][1] += 1
    res: dict = {k: {"cer": a[0] / max(1, a[1]), "cer_logical": a[2] / max(1, a[3]), "wer": a[4] / a[5] if a[5] else None, "lines": a[6]}
                 for k, a in per.items()}  # fmt: skip
    res["_buckets"] = {b: {"cer": v[0] / v[1] if v[1] else None, "chars": v[1]} for b, v in bucket_err.items()} if counts is not None else None
    return res


def load_model(path: str, device: str = "cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build(ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("materialize")
    m.add_argument("--packs", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--family", required=True)
    m.add_argument("--which", default="dev", choices=["dev", "calib", "webdev"])
    m.add_argument("--langs", help="comma-separated languages (default: all of the family)")
    s = sub.add_parser("score")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--dev", required=True)
    s.add_argument("--family", required=True)
    s.add_argument("--counts")
    s.add_argument("--json")
    s.add_argument("--limit", type=int)
    c = sub.add_parser("counts")
    c.add_argument("--packs", required=True)
    c.add_argument("--family", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "materialize":
        materialize(Path(a.packs), Path(a.out), a.family, a.which, langs=set(a.langs.split(",")) if a.langs else None)
    elif a.cmd == "counts":
        Path(a.out).write_text(json.dumps(count_classes(Path(a.packs), a.family), ensure_ascii=False), encoding="utf-8")
    else:
        model, ck = load_model(a.checkpoint)
        charset = ck["charset"]
        counts = json.loads(Path(a.counts).read_text(encoding="utf-8")) if a.counts else None
        fam = FAMILIES[a.family]
        out = {}
        for lang in fam["langs"]:
            if not (Path(a.dev) / lang).exists():  # a dev root may hold only some of the family's languages
                continue
            data = DevSet(Path(a.dev) / lang, charset, input_height(model.config), a.limit)
            out[lang] = score(hyps_of(model, data, charset), data, fam["rtl"], counts, visual=bool(ck["manifest"]["config"]["data"].get("visual_order", True)))
            print(lang, {k: round(v["cer"], 4) for k, v in out[lang].items() if k != "_buckets"}, flush=True)
        if a.json:
            Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
