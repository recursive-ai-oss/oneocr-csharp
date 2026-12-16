#!/usr/bin/env python3
"""Splits the display photo pool into a generated-photo directory and a real-photo directory, for a detector run that weights them apart.

    python3 -m gen.display_real_pool --base POOL/detector --real OUT_YANDEX OUT_SSDI ... --out DIR [--exclude-dev DIR ...]
        [--repeat yuva_eb=6] [--cap rf_7seg_tmnsi=150]

DIR/ai/{train,val}      the base pool without its real photographs (images hard-linked, truth copied)
DIR/real/{train,val}    the base pool's real photographs, plus every `--real` conversion (gen.display_real yandex|ssdi), in the same layout

Both are read by `train.detect_data.load_scene_records`. A real source named in --repeat is written that many times under new ids (a few
dozen photos of one kind would otherwise vanish among thousands). Photos whose id appears under an --exclude-dev directory (the `truth`
folder of a held-out real set, ids as file stems) are left out of both, so a development set built from training-side photographs is never
trained on. Nothing is read off an image: truth files are copied as the converters wrote them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path


def norm(i: str) -> str:
    """Ids differ only by zero padding between converters (yuva-071, yuva-71)."""
    return re.sub(r"-0+(\d)", r"-\1", str(i))


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def put(src_root: Path, split: str, tf: Path, out_root: Path, copies: int, counts: dict, source: str) -> None:
    t = json.loads(tf.read_text())
    img = src_root / split / "images" / t["image"] if "image" in t else next(iter((src_root / split / "images").glob(t["id"] + ".*")), None)
    if img is None or not img.exists():
        return
    for k in range(copies):
        pid = t["id"] if k == 0 else f"{t['id']}-r{k}"
        name = pid + img.suffix
        nt = dict(t, id=pid)
        if "image" in t:
            nt["image"] = name
        link(img, out_root / split / "images" / name)
        (out_root / split / "truth").mkdir(parents=True, exist_ok=True)
        (out_root / split / "truth" / f"{pid}.json").write_text(json.dumps(nt))
        counts.setdefault(source, {}).setdefault(split, 0)
        counts[source][split] += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--real", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-dev", nargs="*", default=[])
    ap.add_argument("--repeat", nargs="*", default=[], help="SOURCE=N")
    ap.add_argument("--cap", nargs="*", default=[], help="SOURCE=N: at most N photos per split of a source, chosen by id hash")
    a = ap.parse_args()
    rep = {k: int(v) for k, v in (s.split("=") for s in a.repeat)}
    cap = {k: int(v) for k, v in (s.split("=") for s in a.cap)}
    out = Path(a.out)
    dev_ids = {norm(p.stem) for d in a.exclude_dev for p in Path(d).rglob("*.json")}
    counts: dict = {"ai": {}, "real": {}, "excluded_dev_ids": len(dev_ids)}
    base = Path(a.base)
    for split in ("train", "val"):
        for tf in sorted((base / split / "truth").glob("*.json")):
            t = json.loads(tf.read_text())
            if norm(t["id"]) in dev_ids:
                continue
            real = t.get("source") == "yuva_eb" or str(t["id"]).startswith("yuva-")
            if real:
                put(base, split, tf, out / "real", rep.get(t.get("source", "yuva_eb"), 1), counts["real"], "yuva_eb")
            else:
                put(base, split, tf, out / "ai", 1, counts["ai"], "ai_generated_photo")
    for r in a.real:
        rr = Path(r)
        for split in ("train", "val"):
            tfs = sorted((rr / split / "truth").glob("*.json"))
            if rr.name in cap:
                tfs = sorted(tfs, key=lambda f: hashlib.sha256(f.stem.encode()).hexdigest())[: cap[rr.name]]
            for tf in tfs:
                t = json.loads(tf.read_text())
                if norm(t["id"]) in dev_ids:
                    continue
                src = t.get("source", rr.name)
                put(rr, split, tf, out / "real", rep.get(src, 1), counts["real"], src)
    (out / "pool.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
