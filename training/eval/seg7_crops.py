"""Line crops of a display photo set, cut from the truth quads the way the page reader cuts a detected line.

    uv run python -m eval.seg7_crops --set DIR [--set DIR ...] --out OUT

DIR holds `truth/<id>.json` (`lines`: text, quad) and the photos in `pages/` or `images/` (one `<id>.*` each); a DIR whose children hold those
instead is searched one level down. Each truth quad becomes an axis-aligned line box; the crop is the reader's rule (Layout/LinePreprocessor.CropBox:
height at least 0.85 of the photo's typical line height, 0.25 of it added above and below, 0.5 of it left and right, clamped to the photo),
written as an 8-bit gray PNG at its own height, with `labels.jsonl` (id `<photo>-l<k>`, text) so any `LineSet` reads it at the model's height.
Lines of turned panels (a box taller than wide holding two or more characters) and lines with characters outside the charset are left out
and counted in `cut.json`. Truth of an evaluation set is for evaluation only: this tool is never pointed at training data.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from PIL import Image

from data import charset as cs

MIN_HEIGHT_FRACTION, VERTICAL_MARGIN, HORIZONTAL_MARGIN = 0.85, 0.25, 0.5  # LinePreprocessor constants of the page reader
BASE = Path(__file__).resolve().parents[1]


def find_sets(root: Path) -> list[Path]:
    if (root / "truth").is_dir():
        return [root]
    return sorted(d for d in root.iterdir() if (d / "truth").is_dir())


def photo_of(d: Path, pid: str) -> Path | None:
    for sub in ("pages", "images", "."):
        for ext in (".jpg", ".jpeg", ".png"):
            p = d / sub / (pid + ext)
            if p.exists():
                return p
    return None


def cut(set_dirs: list[Path], out: Path, charset: list[str]) -> dict:
    (out / "images").mkdir(parents=True, exist_ok=True)
    known = set(charset)
    rows, stats = [], {"photos": 0, "lines": 0, "kept": 0, "turned": 0, "charset": 0, "no_photo": 0}
    for root in set_dirs:
        for d in find_sets(root):
            tag = d.name if d != root else ""
            for tp in sorted((d / "truth").glob("*.json")):
                t = json.loads(tp.read_text(encoding="utf-8"))
                photo = photo_of(d, t["id"])
                if photo is None:
                    stats["no_photo"] += 1
                    continue
                stats["photos"] += 1
                boxes = []
                for ln in t["lines"]:
                    xs, ys = [p[0] for p in ln["quad"]], [p[1] for p in ln["quad"]]
                    boxes.append((min(xs), min(ys), max(xs), max(ys), ln["text"]))
                typical = statistics.median(b[3] - b[1] for b in boxes) if boxes else 0
                with Image.open(photo) as im:
                    g = im.convert("L")
                for k, (x0, y0, x1, y1, text) in enumerate(boxes):
                    stats["lines"] += 1
                    if (y1 - y0) > (x1 - x0) and len(text) >= 2:
                        stats["turned"] += 1
                        continue
                    if any(c not in known for c in text):
                        stats["charset"] += 1
                        continue
                    eff = max(y1 - y0, MIN_HEIGHT_FRACTION * typical)
                    cy, half, m = (y0 + y1) / 2, eff * (0.5 + VERTICAL_MARGIN), eff * HORIZONTAL_MARGIN
                    box = (max(0, int(x0 - m)), max(0, int(cy - half)), min(g.width, int(x1 + m) + 1), min(g.height, int(cy + half) + 1))
                    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                        continue
                    rid = f"{tag + '-' if tag else ''}{t['id']}-l{k}"
                    g.crop(box).save(out / "images" / f"{rid}.png")
                    rows.append({"id": rid, "text": text, "real": bool(t.get("real")), "device": t.get("device")})
                    stats["kept"] += 1
    (out / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out / "cut.json").write_text(json.dumps(stats), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(json.dumps(cut([Path(s) for s in a.set], Path(a.out), cs.load(BASE / "data/charset-v1.txt"))))


if __name__ == "__main__":
    main()
