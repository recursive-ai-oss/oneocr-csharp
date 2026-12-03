"""Exports a script-family checkpoint to model container v1 (crnn-v0 layer graph, family charset, `scripts` member, per-script calibration).

    uv run python -m export.family --checkpoint best.pt --family cjk --calibration cal.json --out cjk.onm --version 0.1.0 \
        --dev DIR [--report report.json]

The fp16-rounded, batch-norm-folded weights are re-read from the written file and scored on the dev crops next to the fp32 checkpoint
(a file is not accepted on the strength of the fp32 numbers), and single-thread CPU latency is measured on a 32 x 1000-equivalent line
(the crop height of this model, 1000 * height / 32 wide), a proxy for the C# kernels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from data.families_ms import FAMILIES
from eval.ms_lines import DevSet, evaluate_dev, load_model
from export.container import read_container, write_container
from models import fold, load_folded, macs_per_column
from models.crnn import input_height

EXPORT_CONFIG_DROP = ("input_height", "fc_fp32", "arch")


def cpu_latency_ms(model, width: int, reps: int = 10) -> float:
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    m = model.cpu().eval()
    h = input_height(m.config)
    x = torch.randn(1, 1, h, width)
    with torch.no_grad():
        for _ in range(2):
            m(x)
        t = time.perf_counter()
        for _ in range(reps):
            m(x)
        dt = (time.perf_counter() - t) / reps
    torch.set_num_threads(prev)
    return dt * 1000


def export_family(ck: dict, model, family: str, path: Path, version: str, calibration: dict, name: str, extra: dict) -> dict:
    fam = FAMILIES[family]
    h = input_height(model.config)
    config = {k: v for k, v in model.config.items() if k not in EXPORT_CONFIG_DROP}
    manifest = {
        "architecture": "crnn-v0",
        "name": name,
        "version": version,
        "license": "MIT OR Apache-2.0",
        "input": {"height": h, "channels": 1, "mean": 0.5, "std": 0.5, "invert": False},
        "charset": ck["charset"],
        "config": config,
        "calibration": calibration,
        "scripts": fam["scripts"],
        "provenance": {"step": ck["step"], "run": {k: ck["manifest"].get(k) for k in ("seed", "git_commit", "charset_sha256", "data", "parameters")},
                       "train_config": ck["manifest"]["config"], **extra},  # fmt: skip
    }
    tensors = {k: v.numpy() for k, v in fold(model.cpu().eval()).items()}
    write_container(path, manifest, tensors, version=1)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="0.1.0")
    ap.add_argument("--name", default=None)
    ap.add_argument("--dev", help="dev crops root (per-language directories) for the fp32 vs fp16 comparison")
    ap.add_argument("--report")
    a = ap.parse_args()

    model, ck = load_model(a.checkpoint, "cpu")
    cal = json.loads(Path(a.calibration).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    export_family(ck, model, a.family, out, a.version, cal, a.name or f"line-recognizer-{a.family}", {})

    written, tensors = read_container(out)
    assert written["charset"] == ck["charset"] and written["scripts"] == FAMILIES[a.family]["scripts"]
    ref = {k: v.half().float().numpy() for k, v in fold(model).items()}
    assert all((tensors[k] == ref[k]).all() for k in ref), "round trip mismatch"
    params = sum(v.size for v in tensors.values())
    h = input_height(model.config)
    rep = {"file": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "bytes": out.stat().st_size, "parameters": params,
           "fp16_tensor_mb": round(params * 2 / 1e6, 2), "macs_per_column": macs_per_column(model.config),
           "cpu_ms_per_32x1000_line_1thread": round(cpu_latency_ms(model, 1000 * h // 32), 1), "input_height": h}  # fmt: skip
    if a.dev:
        folded = load_folded(model.config, {k: torch.from_numpy(v) for k, v in tensors.items()}).cuda()
        fp32 = model.cuda().eval()
        cmp = {}
        for lang in FAMILIES[a.family]["langs"]:
            data = DevSet(Path(a.dev) / lang, ck["charset"], h)
            cmp[lang] = {"fp32": evaluate_dev(fp32, data, ck["charset"], amp=False)["cer"], "fp16_folded": evaluate_dev(folded, data, ck["charset"], amp=False)["cer"]}
        rep["dev_cer_fp32_vs_fp16"] = cmp
    print(json.dumps(rep, indent=1))
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
