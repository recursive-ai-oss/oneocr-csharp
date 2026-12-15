"""Exports the candidate verifier to model container v1 (architecture `docverify-v1`) and writes its parity fixtures.

    uv run python -m export.docverify --checkpoint best.pt --out docverify.onm --version 0.1.0 \
        --thresholds fp1=0.93,fp2=0.88 [--threshold fp2]
    uv run python -m export.docverify fixtures --model docverify.onm --cands DIR --out testdata/parity/docverify-v1 [--n 8]

Container: the usual envelope with `input` `{"height": 96, "width": 96, "channels": 1 or 2, "mean": 0.5, "std": 0.5, "invert": false}`;
`charset` is `<blank>` then the two class names (the class list, as in the script identifier); `config` is `{"conv": [...], "classes": 2,
"aspect_channel": bool, "labels": [...], "temperature": 1.0, "crop": {...}, "postprocess": {"threshold": T, "thresholds": {...}}}`; tensors
`conv.<i>.weight/bias` and `fc.weight/bias`, f16, batch norm folded in float64. The forward pass is the script identifier's: conv blocks
(stride 1,
zero padding as listed, ReLU, max-pool), the mean over the remaining columns (one, after the last unpadded convolution), `fc`, softmax; the
probability of class 1 is the candidate's score. When `aspect_channel` is true the second input plane is constant
`clamp(ln(w / h), -2, 2) / 2`.

Fixtures: real candidate crops (uint8, as the library cuts them) with the network input, every layer's float32 output, the float64 floor and
the probabilities. Raw little-endian float32, each file under 1 MB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from export.container import read_container, write_container
from models.docverify import LABELS, SIZE, DocVerify, fold_batch_norm, make_input, reference_forward
from train.docverify import CandSet

CROP = {"size": SIZE, "margin": 0.15, "gray": "(77 R + 150 G + 29 B + 128) >> 8", "resize": "Auto filter in gamma space",
        "note": "the quad is widened by 15% of its width and height on each side of the straightened frame"}  # fmt: skip


def export(ck: dict, path: Path, version: str, thresholds: dict[str, float], default: str) -> dict:
    model = DocVerify(ck["config"])
    model.load_state_dict(ck["model"])
    config = {k: v for k, v in model.config.items() if k not in ("dropout", "aux")}  # training-only options
    config["labels"] = list(LABELS)
    config["temperature"] = 1.0
    config["crop"] = CROP
    config["postprocess"] = {"threshold": thresholds[default], "thresholds": thresholds}
    manifest = {
        "architecture": "docverify-v1",
        "name": "document-verifier",
        "version": version,
        "license": "MIT OR Apache-2.0",
        "input": {"height": SIZE, "width": SIZE, "channels": 2 if model.config.get("aspect_channel") else 1, "mean": 0.5, "std": 0.5,
                  "invert": False},  # fmt: skip
        "charset": ["<blank>", *LABELS],
        "config": config,
        "calibration": {"raw": "word-mean-max-run", "scripts": {}},
        "provenance": {"step": ck["step"], "run": {k: ck["manifest"].get(k) for k in ("seed", "git_commit", "data", "parameters")},
                       "train_config": ck["manifest"]["config"]},  # fmt: skip
    }
    write_container(path, manifest, {k: v.numpy() for k, v in fold_batch_norm(model.eval()).items()}, version=1)
    return manifest


def latency_ms(model: DocVerify, reps: int = 100) -> float:
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    m = model.cpu().eval()
    x = torch.randn(1, 2 if m.config.get("aspect_channel") else 1, SIZE, SIZE)
    with torch.no_grad():
        for _ in range(10):
            m(x)
        t = time.perf_counter()
        for _ in range(reps):
            m(x)
        dt = (time.perf_counter() - t) / reps
    torch.set_num_threads(prev)
    return dt * 1000


def macs(model: DocVerify) -> int:
    total, h, w, cin = 0, SIZE, SIZE, 2 if model.config.get("aspect_channel") else 1
    for c in model.config["conv"]:
        kh, kw = c["kernel"]
        h, w = h + 2 * c["padding"][0] - kh + 1, w + 2 * c["padding"][1] - kw + 1
        total += h * w * kh * kw * cin * c["out"]
        if c["pool"]:
            h, w = h // c["pool"][0], w // c["pool"][1]
        cin = c["out"]
    return total + cin * model.config["classes"]


def fixtures(a) -> None:
    manifest, tensors = read_container(a.model)
    config = manifest["config"]
    t = {k: torch.from_numpy(v) for k, v in tensors.items()}
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    # a spread of candidates from each directory (comma separated): positives and negatives, Hough and model, documents and
    # document-free pictures
    rng = np.random.default_rng(7)
    sets = [CandSet(Path(c)) for c in a.cands.split(",")]
    pick: list[tuple[CandSet, int]] = []
    for cs in sets:
        wrong = (cs.label == 0) & ~cs.is_model
        pools = [np.nonzero((cs.label == 1) & ~cs.is_model)[0], np.nonzero((cs.label == 1) & cs.is_model)[0],
                 np.nonzero(wrong & (cs.worst < 9))[0], np.nonzero(wrong & (cs.worst >= 9))[0]]  # fmt: skip
        pools = [p for p in pools if len(p)]
        for i in range(-(-a.n // len(sets))):
            pick.append((cs, int(rng.choice(pools[i % len(pools)]))))
    rows, floor = [], {}
    for cs, i in pick:
        crop = torch.from_numpy(cs.crops[cs.crop[i]])[None]
        asp = torch.tensor([cs.aspect[i]])
        x = make_input(crop, asp, config)
        o32, o64 = reference_forward(config, t, x), reference_forward(config, t, x.double(), torch.float64)
        name = f"{cs.name}-c{i}"
        (out / "data" / f"{name}.crop.u8").write_bytes(crop.numpy().tobytes())
        entries = []
        for lname, arr in [("input", x[0])] + list(o32.items()):
            arr = arr.contiguous().float()
            f = out / "data" / f"{name}.{lname}.f32"
            f.write_bytes(arr.numpy().astype("<f4").tobytes())
            assert f.stat().st_size < 1_000_000
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            entries.append({"name": lname, "shape": list(arr.shape), "file": f"data/{f.name}", "sha256": digest})
            if lname != "input":
                s = floor.setdefault(lname, {"max_abs": 0.0})
                s["max_abs"] = max(s["max_abs"], float((o32[lname].double() - o64[lname]).abs().max()))
        prob = torch.softmax(o32["fc"], -1).tolist()
        rows.append({"id": name, "crop": f"data/{name}.crop.u8", "aspect": float(cs.aspect[i]), "layers": entries, "probabilities": prob,
                     "label": int(cs.label[i])})  # fmt: skip
    doc = {"architecture": "docverify-v1", "model": "model.onm", "model_sha256": hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),
           "dtype": "float32 little-endian, row-major, CHW", "crop_bytes": "uint8 gray, 96 rows of 96",
           "fp32_vs_fp64_floor_max_abs": {k: v["max_abs"] for k, v in floor.items()}, "candidates": rows}  # fmt: skip
    (out / "fixtures.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"{len(rows)} candidates -> {out}; floor {json.dumps({k: v['max_abs'] for k, v in floor.items()})}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "fixtures":
        sys.argv.pop(1)
        ap = argparse.ArgumentParser()
        ap.add_argument("--model", required=True)
        ap.add_argument("--cands", required=True, help="a candidate directory (dev: crops are real, never trained on)")
        ap.add_argument("--out", required=True)
        ap.add_argument("--n", type=int, default=8)
        fixtures(ap.parse_args())
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="0.1.0")
    ap.add_argument("--thresholds", required=True, help="name=value,... (probabilities picked on the dev negatives)")
    ap.add_argument("--threshold", default="fp2", help="which of the thresholds is config.postprocess.threshold")
    a = ap.parse_args()
    th = {k: float(v) for k, v in (kv.split("=") for kv in a.thresholds.split(","))}
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    export(ck, out, a.version, th, a.threshold)
    _, tensors = read_container(out)
    model = DocVerify(ck["config"])
    model.load_state_dict(ck["model"])
    ref = {k: v.half().float().numpy() for k, v in fold_batch_norm(model.eval()).items()}
    assert all((tensors[k] == ref[k]).all() for k in ref), "round trip mismatch"
    params = sum(v.size for v in tensors.values())
    print(json.dumps({"file": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "bytes": out.stat().st_size,
                      "parameters": params, "fp16_tensor_kb": round(params * 2 / 1e3, 1), "mmacs": round(macs(model) / 1e6, 1),
                      "cpu_ms_per_candidate_1thread": round(latency_ms(model), 3)}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
