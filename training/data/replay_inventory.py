"""Inventory of the datasets the detector and recognizer chains train on: present, hash-checked, or missing with the command that makes them.

    uv run python -m data.replay_inventory check  [--home DIR] [--json FILE]    # status of every entry
    uv run python -m data.replay_inventory record [--home DIR]                    # write the hashes of what is present to data/replay-manifest.json

An entry is `ok` when it is present and its hash matches the committed split digest (fetched datasets), the page set's own run manifest (generated
pages) or the hash recorded in data/replay-manifest.json (line sets and crops); `present` when it is there but nothing earlier was recorded to
compare with (a first `record` fixes that); `differs` when a hash disagrees; `missing` otherwise, with the generator command. Nothing is
downloaded or generated here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "replay-manifest.json"

# stage: which chain uses it. kind: datasets | pages | labels (a directory of labels.jsonl files, glob) | windows | exists
ENTRIES = [
    # ---- detector chain (dbnet-lite-v1 0.3.0 and the joint run)
    {"name": "doclaynet", "stage": "detector", "kind": "datasets", "path": "datasets/doclaynet/1.0.0", "split_file": "datasets/splits/doclaynet-1.0.0.json",
     "regen": "python3 datasets/fetch_doclaynet.py && python3 datasets/fetch_doclaynet_extra.py"},
    {"name": "publaynet", "stage": "detector", "kind": "datasets", "path": "datasets/publaynet/1.0.0", "split_file": "datasets/splits/publaynet-1.0.0.json",
     "regen": "python3 datasets/fetch_publaynet.py && python3 datasets/filter_publaynet_licence.py"},
    {"name": "cord", "stage": "both", "kind": "datasets", "path": "datasets/cord/v2", "split_file": "datasets/splits/cord-v2.json", "regen": "python3 datasets/fetch_cord.py"},
    {"name": "pages-light", "stage": "detector", "kind": "pages", "path": "data/pages/light", "regen": "pages/make_set.sh OUT 20260101 2000 250 8  (configs/pages-v0.yaml)"},
    {"name": "pages-dark", "stage": "detector", "kind": "pages", "path": "data/pages/dark", "regen": "uv run python -m pages --config configs/pages-dark.yaml ..."},
    {"name": "web-windows", "stage": "detector", "kind": "windows", "path": "data/replay/web-windows", "regen": "uv run python -m gen.web_lines render --config configs/web-lines-v1.yaml --windows-dir OUT/windows ..."},
    {"name": "display-scenes", "stage": "detector", "kind": "labels", "path": "data/display/scenes", "glob": "*/manifest-s*.json", "regen": "gen/make_display_joint.sh scenes"},
    {"name": "pages-devices", "stage": "detector", "kind": "pages", "path": "data/display/pages-devices", "regen": "gen/make_display_joint.sh pages"},
    # ---- recognizer chain (crnn-v0 0.7.1 stages and the joint run)
    {"name": "lines-joint-main", "stage": "recognizer", "kind": "labels", "path": "data/replay/lines-joint/clean/train", "glob": "labels.jsonl", "regen": "CFG=configs/lines-joint.yaml gen/make_lines_r1.sh OUT"},
    {"name": "lines-joint-replay", "stage": "recognizer", "kind": "labels", "path": "data/replay/lines-joint/clean", "glob": "*_train/labels.jsonl", "regen": "CFG=configs/lines-joint.yaml gen/make_lines_r1.sh OUT"},
    {"name": "lines-joint-val", "stage": "recognizer", "kind": "labels", "path": "data/replay/lines-joint", "glob": "*_val/labels.jsonl", "regen": "CFG=configs/lines-joint.yaml gen/make_lines_r1.sh OUT materialize"},
    {"name": "web-lines", "stage": "recognizer", "kind": "labels", "path": "data/replay/web-lines", "glob": "*/labels.jsonl", "regen": "uv run python -m gen.web_lines render --config configs/web-lines-v1.yaml --out OUT"},
    {"name": "cord-lines", "stage": "recognizer", "kind": "labels", "path": "data/replay/cord-lines", "glob": "*/finder/labels.jsonl", "regen": "gen/make_cord_lines.sh OUT"},
    {"name": "phone-lines", "stage": "recognizer", "kind": "labels", "path": "data/replay/phone-lines", "glob": "*/*/labels.jsonl", "regen": "gen/make_phone_lines.sh OUT"},
    {"name": "gen-receipt-crops", "stage": "recognizer", "kind": "labels", "path": "data/replay/gen-receipts/crops", "glob": "*/finder/labels.jsonl",
     "regen": "NOT REGENERABLE HERE: needs the Gemini photos and their Sonnet transcriptions (generation closed); see the owner decision in the data notes"},
    {"name": "display-lines", "stage": "recognizer", "kind": "labels", "path": "data/display/lines", "glob": "disp_*/labels.jsonl", "regen": "gen/make_display_joint.sh lines"},
    {"name": "display-scene-lines", "stage": "recognizer", "kind": "labels", "path": "data/display/scenes/train", "glob": "lines-s*/labels.jsonl", "regen": "gen/make_display_joint.sh scenes"},
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def combined(files: list[Path]) -> str:
    return hashlib.sha256("".join(f"{f.name}:{sha(f)}\n" for f in files).encode()).hexdigest()


def check(e: dict, home: Path, recorded: dict, repo: Path) -> dict:
    root = home / e["path"]
    r = {"name": e["name"], "stage": e["stage"], "path": str(e["path"]), "status": "missing", "detail": "", "regen": e["regen"]}
    if not root.exists():
        return r
    k = e["kind"]
    if k == "datasets":
        done = root / "splits.json"
        if not done.exists():
            r["detail"] = "no splits.json"
            return r
        want = json.loads((repo / e["split_file"]).read_text())
        got = json.loads(done.read_text())
        same = want == got
        r["status"], r["detail"] = ("ok", "split digests equal the committed ones") if same else ("differs", "splits.json differs from the committed digests")
    elif k == "pages":
        parts, bad, n = [], 0, 0
        for split in sorted(p.name for p in root.iterdir() if (p / "manifest.jsonl").exists()):
            d = root / split
            rows = [json.loads(x) for x in (d / "manifest.jsonl").read_text().splitlines() if x]
            run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
            ok_rows = [x for x in rows if "error" not in x]
            n += len(ok_rows)
            if run.get("manifest_sha256") and run["manifest_sha256"] != sha(d / "manifest.jsonl"):
                bad += 1
            rng = random.Random(7)
            for x in rng.sample(ok_rows, min(60, len(ok_rows))):  # a sample of image files against the manifest's own hashes
                img = next(iter((d / "images").glob(x["id"] + ".*")), None)
                if img is None or sha(img) != x["image_sha256"]:
                    bad += 1
            parts.append(f"{split}={len(ok_rows)}")
        r["status"] = "ok" if not bad else "differs"
        r["detail"] = " ".join(parts) + (f"; {bad} hash mismatches" if bad else "; manifest and sampled images match their run manifests")
    elif k in ("labels", "windows"):
        files = sorted(root.glob(e.get("glob", "windows.jsonl"))) if k == "labels" else sorted(root.glob("*/windows.jsonl"))
        if not files:
            r["detail"] = "directory present, no label files"
            return r
        n = sum(sum(1 for _ in f.open()) for f in files)
        h = combined(files)
        r["detail"] = f"{len(files)} files, {n} rows, sha256 {h[:12]}"
        old = recorded.get(e["name"])
        r["status"] = "present" if not old else ("ok" if old["sha256"] == h else "differs")
        r["sha256"], r["rows"] = h, n
    else:
        r["status"] = "present"
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "record"])
    ap.add_argument("--home", default=os.environ.get("ONEOCR_HOME", str(Path.home() / "oneocr")))
    ap.add_argument("--json")
    a = ap.parse_args()
    home, repo = Path(a.home), HERE.parent
    recorded = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    rows = [check(e, home, recorded, repo) for e in ENTRIES]
    if a.cmd == "record":
        for r in rows:
            if "sha256" in r:
                recorded[r["name"]] = {"sha256": r["sha256"], "rows": r["rows"]}
        MANIFEST.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n")
    for r in rows:
        print(f"{r['status']:8} {r['stage']:10} {r['name']:22} {r['detail']}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0 if all(r["status"] in ("ok", "present") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
