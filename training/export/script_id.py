"""Exports the script identifier to model container v1 (architecture `script-id-v0`) and writes its parity fixtures.

    uv run python -m export.script_id --checkpoint best.pt --out script-id.onm --version 0.1.0 [--temperature T] [--dev DIR --report R.json]
    uv run python -m export.script_id fixtures --model script-id.onm --dev DIR --out OUT_DIR [--n 12]

Container layout: the usual envelope (`input` height 32, grayscale, mean 0.5, std 0.5), `charset` holds `<blank>` then the class names (it is
the class list, not an output alphabet), `config` is `{"conv": [...], "classes": N, "labels": [{"name", "script"}...], "temperature": T}`,
tensors `conv.<i>.weight/bias` and `fc.weight/bias`, all f16 with batch norm folded in. Forward: conv blocks as in crnn-v0 (stride 1, zero
padding, ReLU, max-pool; the height must reach 1), then the mean over the line's columns (sum in float32 left to right divided by the
column count), then `fc`, then softmax of `logits / temperature`. A line narrower than the column stride reads as one column.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from PIL import Image

from export.container import read_container, write_container
from models.script_id import LABELS, ScriptID, fold_batch_norm, reference_forward, use_labels
from train.data import load_gray, normalize


def export(ck: dict, path: Path, version: str, temperature: float) -> dict:
    use_labels(ck["config"]["classes"])
    model = ScriptID(ck["config"])
    model.load_state_dict(ck["model"])
    config = {k: v for k, v in model.config.items() if k != "input_height"}
    config["labels"] = [{"name": n, "script": s} for n, s in LABELS]
    config["temperature"] = temperature
    manifest = {
        "architecture": "script-id-v0",
        "name": "script-identifier",
        "version": version,
        "license": "MIT OR Apache-2.0",
        "input": {"height": 32, "channels": 1, "mean": 0.5, "std": 0.5, "invert": False},
        "charset": ["<blank>"] + [n for n, _ in LABELS],
        "config": config,
        "calibration": {"raw": "word-mean-max-run", "scripts": {}},
        "provenance": {"step": ck["step"], "run": {k: ck["manifest"].get(k) for k in ("seed", "git_commit", "charset_sha256", "data", "parameters")},
                       "train_config": ck["manifest"]["config"]},  # fmt: skip
    }
    write_container(path, manifest, {k: v.numpy() for k, v in fold_batch_norm(model.eval()).items()}, version=1)
    return manifest


def latency_ms(model: ScriptID, width: int = 320, reps: int = 50) -> float:
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    m = model.cpu().eval()
    x = torch.randn(1, 1, 32, width)
    with torch.no_grad():
        for _ in range(5):
            m(x)
        t = time.perf_counter()
        for _ in range(reps):
            m(x)
        dt = (time.perf_counter() - t) / reps
    torch.set_num_threads(prev)
    return dt * 1000


def fixtures(a) -> None:
    manifest, tensors = read_container(a.model)
    use_labels(manifest["config"]["classes"])
    t = {k: torch.from_numpy(v) for k, v in tensors.items()}
    out = Path(a.out)
    (out / "lines").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(exist_ok=True)
    shutil.copyfile(a.model, out / "model.onm")
    rows = []
    seen = set()
    for lab in sorted(Path(a.dev).glob("*/*/labels.jsonl")):
        lang_dir = lab.parent
        if lang_dir.resolve() in seen:  # linked duplicates (the joint candidate's dev directory)
            continue
        seen.add(lang_dir.resolve())
        r = [json.loads(ln) for ln in (lang_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln]
        r = [x for x in r if 60 <= x["w"] <= 400]
        rows += [(lang_dir, x) for x in r[:: max(1, len(r) // 2)][:2]]
    rows = rows[:: max(1, len(rows) // a.n)][: a.n]
    lines, floor = [], {}
    T = manifest["config"]["temperature"]
    for lang_dir, r in rows:
        png = out / "lines" / (r["id"] + ".png")
        with Image.open(lang_dir / "images" / (r["id"] + ".png")) as im:
            im = im.convert("L").resize((max(1, round(im.width * 32 / im.height)), 32), Image.BICUBIC)
            im.save(png)
        x = torch.from_numpy(normalize(load_gray(png)))[None, None]
        o32, o64 = reference_forward(manifest["config"], t, x), reference_forward(manifest["config"], t, x, torch.float64)
        entries = []
        for name, arr in [("input", x[0])] + list(o32.items()):
            arr = arr.contiguous().float()
            f = out / "data" / f"{r['id']}.{name}.f32"
            f.write_bytes(arr.numpy().astype("<f4").tobytes())
            assert f.stat().st_size < 1_000_000
            entries.append({"name": name, "shape": list(arr.shape), "file": f"data/{f.name}", "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
            if name != "input":
                d = (o32[name].double() - o64[name]).abs()
                s = floor.setdefault(name, {"max_abs": 0.0})
                s["max_abs"] = max(s["max_abs"], float(d.max()))
        probs = torch.softmax(o32["fc"] / T, -1)
        lines.append({"id": r["id"], "png": f"lines/{png.name}", "language": r["lang"], "layers": entries, "probabilities": probs.tolist(),
                      "answer": LABELS[int(probs.argmax())][0]})  # fmt: skip
    doc = {"architecture": "script-id-v0", "model": "model.onm", "model_sha256": hashlib.sha256((out / "model.onm").read_bytes()).hexdigest(),
           "dtype": "float32 little-endian, row-major", "temperature": T, "fp32_vs_fp64_floor": floor, "lines": lines}
    (out / "fixtures.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(lines)} lines -> {out}; floor {json.dumps(floor)}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "fixtures":
        sys.argv.pop(1)
        ap = argparse.ArgumentParser()
        ap.add_argument("--model", required=True)
        ap.add_argument("--dev", required=True, help="the dev root: <family>/<language>/ crop directories")
        ap.add_argument("--out", required=True)
        ap.add_argument("--n", type=int, default=12)
        fixtures(ap.parse_args())
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="0.1.0")
    ap.add_argument("--temperature", type=float, default=1.0)
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    export(ck, out, a.version, a.temperature)
    written, tensors = read_container(out)
    model = ScriptID(ck["config"])
    model.load_state_dict(ck["model"])
    ref = {k: v.half().float().numpy() for k, v in fold_batch_norm(model.eval()).items()}
    assert all((tensors[k] == ref[k]).all() for k in ref), "round trip mismatch"
    params = sum(v.size for v in tensors.values())
    print(json.dumps({"file": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "bytes": out.stat().st_size, "parameters": params,
                      "fp16_tensor_kb": round(params * 2 / 1e3, 1), "cpu_ms_w320_1thread": round(latency_ms(model), 2)}, indent=1))


if __name__ == "__main__":
    main()
